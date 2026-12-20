"""Fetch NYC 311 one month at a time and prepare chronological, local snapshots."""

from difflib import SequenceMatcher
from itertools import combinations
import os
from pathlib import Path
import re
import time
import unicodedata
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import pandas as pd
import polars as pl

PROJECT = Path(__file__).resolve().parents[1]
ENDPOINT = "https://data.cityofnewyork.us/resource/erm2-nwe9.csv"
FIELDS = (
    "unique_key created_date closed_date agency complaint_type descriptor descriptor_2 status "
    "borough location_type open_data_channel_type bbl latitude longitude community_board "
    "council_district police_precinct incident_zip address_type city vehicle_type "
    "bridge_highway_name bridge_highway_direction road_ramp bridge_highway_segment"
).split()
ZONE = "America/New_York"
PAGE_SIZE = 50_000


def local_root():
    return Path(os.getenv("NYC_DATA_DIR", PROJECT.parent / "NYC311_local")).expanduser().resolve()


def _page(query):
    headers = {"Accept": "text/csv", "User-Agent": "NYC311-course-project/1.0"}
    if token := os.getenv("NYC_APP_TOKEN"):
        headers["X-App-Token"] = token
    req = Request(ENDPOINT + "?" + urlencode(query), headers=headers)
    for attempt in range(6):
        try:
            with urlopen(req, timeout=150) as response:
                return pl.read_csv(response.read(), infer_schema=False, null_values="")
        except (URLError, TimeoutError, ConnectionError) as exc:
            if isinstance(exc, HTTPError) and exc.code not in (408, 429, 500, 502, 503, 504):
                raise
            if attempt == 5:
                raise
            time.sleep(2**attempt)


def fetch_month(start):
    """Fetch a calendar month in pages ordered by the unique request ID."""
    stop = start + pd.DateOffset(months=1)
    where = f"created_date >= '{start:%Y-%m-%d}T00:00:00' AND created_date < '{stop:%Y-%m-%d}T00:00:00'"
    query = {"$select": ",".join(FIELDS), "$order": "unique_key", "$limit": PAGE_SIZE}
    pages = []
    while True:
        page = _page({**query, "$where": where, "$offset": len(pages) * PAGE_SIZE})
        if page.columns != FIELDS:
            raise ValueError(f"Unexpected NYC Open Data schema: {page.columns}")
        if page.height:
            pages.append(page)
        if page.height < PAGE_SIZE:
            break
    if not pages:
        raise ValueError(f"NYC 311 не вернул данные за {start:%Y-%m}. Проверьте доступность периода.")
    rows = pl.concat(pages)
    if rows["unique_key"].null_count() or rows["unique_key"].n_unique() != len(rows):
        raise ValueError(f"Non-unique NYC 311 IDs for {start:%Y-%m}")
    if (
        rows["created_date"].str.slice(0, 10).n_unique() != start.days_in_month
        or not rows["created_date"].str.starts_with(f"{start:%Y-%m}-").all()
    ):
        raise ValueError(f"Неполный месяц в NYC Open Data: {start:%Y-%m}")
    return rows


def _unix(column):
    # A local timestamp in the repeated hour has two possible UTC values.
    return (
        pl.col(column)
        .str.to_datetime(format="%Y-%m-%dT%H:%M:%S%.f", strict=False, time_unit="us")
        .dt.replace_time_zone(ZONE, ambiguous="null", non_existent="null")
        .dt.epoch("s")
        .fill_null(-1)
    )


def prepare_month(raw, november=False, quarter=False):
    """Labels are isolated before the November prediction table is assembled."""
    raw = raw.with_columns(
        pl.when(pl.col("closed_date") < "2026-12-15").then(pl.col("closed_date")).alias("closed_date")
    ).with_columns(_unix("created_date").alias("ts"), _unix("closed_date").alias("stop"))
    ts, stop = pl.col("ts"), pl.col("stop")
    topic = pl.col("complaint_type")
    valid_topic = ~topic.str.strip_chars().is_in(["", "Unspecified", "Unknown", "UNKNOWN"])
    marker = (
        (pl.col("agency") == "DOHMH")
        & (topic == "Food Poisoning")
        & (pl.col("created_date").str.slice(11, 8) == "00:00:00")
        & (stop - ts).is_in([1, 2])
    )
    valid = (
        (ts > 0)
        & (pl.col("status") == "Closed")
        & (stop - ts).is_between(1, 6480000)
        & ~marker
        & valid_topic
    )
    rows = raw.with_columns(valid.fill_null(False).alias("good"))
    outcomes = None
    if quarter:
        outcomes = (
            rows.filter("good")
            .select(pl.col("unique_key").cast(pl.Int64), "ts", "stop")
            .sort(["ts", "unique_key"])
        )
    if november:
        outcomes = rows.select(
            "unique_key",
            "ts",
            "stop",
            "good",
            "status",
            "closed_date",
            "complaint_type",
            "borough",
            "agency",
            "created_date",
        )
        rows = rows.with_columns(valid_topic.fill_null(False).alias("good"))
    # Administrative history may include earlier closures but no December events.
    observed = pl.col("closed_date") < "2026-12-01"
    rows = (
        rows.filter(ts > 0)
        .with_columns(
            pl.when(observed).then(pl.col("closed_date")).alias("closed_date"),
            pl.when(observed).then(stop).otherwise(-1).alias("stop"),
        )
        .drop("status")
        .sort(["ts", "unique_key"])
    )
    return rows, outcomes


def _save(frame, path):
    tmp = path.with_suffix(".partial")
    frame.write_parquet(tmp, compression="zstd")
    tmp.replace(path)


def prepare_snapshot(root, stage):
    """Reuse complete local tables. A first run requires only access to NYC Open Data."""
    if stage not in ("development", "extension"):
        raise ValueError(stage)
    folder = root / "data"
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / f"{stage}.parquet"
    outcomes = folder / "outcomes.parquet"
    if target.is_file() and (stage == "development" or outcomes.is_file()):
        return target
    start, end = ("2020-01", "2025-09") if stage == "development" else ("2025-10", "2026-11")
    parts = root / "months"
    parts.mkdir(exist_ok=True)
    files = []
    for period in pd.period_range(start, end, freq="M"):
        path = parts / f"{period}.parquet"
        files.append(path)
        november = str(period) == "2026-11"
        quarter = "2026-07" <= str(period) <= "2026-09"
        label_file = parts / f"{period}_labels.parquet" if quarter else outcomes
        if path.is_file() and (not (quarter or november) or label_file.is_file()):
            continue
        raw = fetch_month(period.start_time)
        clean, labels = prepare_month(raw, november, quarter)
        if labels is not None:
            _save(labels, label_file)
        _save(clean, path)
        print(period, "записей", len(raw), "исключено по времени", len(raw) - len(clean), flush=True)
    if stage == "extension":
        prepare_quarter(root)
    stream = pl.scan_parquet(files)
    count, unique = stream.select(pl.len(), pl.col("unique_key").n_unique()).collect().row(0)
    if count != unique:
        raise ValueError("Повторные unique_key между месяцами")
    tmp = target.with_suffix(".partial")
    stream.sink_parquet(tmp, compression="zstd", maintain_order=True)
    tmp.replace(target)
    return target


def prepare_quarter(root):
    # Some September closures fall in December, after the feature cutoff.
    target = root / "data/quarter.parquet"
    if target.exists():
        return target
    previous = root / "unified/data/quarter.parquet"
    if previous.exists():
        return previous
    blocks = []
    for m in ("2026-07", "2026-08", "2026-09"):
        path = root / "months" / f"{m}_labels.parquet"
        if path.exists():
            blocks.append(pl.read_parquet(path))
        else:
            _, labels = prepare_month(fetch_month(pd.Timestamp(m + "-01")), quarter=True)
            blocks.append(labels)
    _save(pl.concat(blocks), target)
    return target


def cache_ready(root, fresh=False):
    """Existing GPU predictions are optional. A partial cache must never be scored."""
    valid = ["2025-07", "2025-08", "2025-09", "2026-08", "2026-11"]
    months = [str(x) for x in pd.period_range("2024-10", "2026-08", freq="M")] + ["2026-11"]
    files = [
        "data/development.parquet",
        "data/extension.parquet",
        "data/outcomes.parquet",
        "report/diagnostic.parquet",
        "report/anomaly.csv",
        "models/direct.cbm",
        "models/direct_inputs.parquet",
        "models/meta_weight_weights.cbm",
        "unified/report/granularity.csv",
        "unified/data/quarter.parquet",
    ]
    files += [f"features/{m}.parquet" for m in months]
    files += [f"unified/features/{m}.parquet" for m in valid + ["quarter"]]
    for prefix, dates in [("", valid), ("unified/", valid + ["2026-07"])]:
        files += [f"{prefix}models/{m}_tail50_{seed}.cbm" for m in dates for seed in (42, 109, 311)]
    if fresh:

        def located(name):
            for old, new in [
                ("unified/", "unified/work/fresh/"),
                ("features/", "rebuilt/"),
                ("models/", "work/new_models/"),
                ("report/", "work/new_report/"),
            ]:
                if name.startswith(old):
                    return new + name.removeprefix(old)
            return name

        files = [located(name) for name in files]
    return all((root / name).is_file() and (root / name).stat().st_size > 0 for name in files)


def raw_stream(source, extension):
    """Join consecutive snapshots in registration order for one training run."""
    files = [source / "development.parquet"]
    if extension:
        files.append(source / "extension.parquet")
    q = pl.scan_parquet(files)
    n, i = q.select(pl.len(), pl.col("unique_key").n_unique()).collect().row(0)
    assert n == i
    assert q.select(pl.col("ts").diff().min()).collect().item() >= 0
    q.sink_parquet("raw.parquet", compression="zstd")
    print(n, "unique registrations")


def canonical(source):
    agency = pl.col("agency")
    name = pl.col("complaint_type")
    tag = name.str.strip_chars().str.to_uppercase()
    label = (
        pl.when(agency == "HPD")
        .then(tag)
        .when((agency == "DOHMH") & (tag == "MOLD"))
        .then(pl.lit("Mold"))
        .when((agency == "DOHMH") & (tag == "ASBESTOS"))
        .then(pl.lit("Asbestos"))
        .when((agency == "DOB") & tag.is_in(["BUILDING MARSHAL'S OFFICE", "BUILDING MARSHALS OFFICE"]))
        .then(pl.lit("Building Marshal's Office"))
        .when((agency == "DSNY") & tag.is_in(["LITTER BASKET REQUEST", "LITTER BASKET / REQUEST"]))
        .then(pl.lit("Litter Basket Request"))
        .otherwise(name)
    )
    return source.with_columns(label.alias("complaint_type"))


def normalized_snapshots(root, folder):
    folder.mkdir(exist_ok=True, parents=True)
    for name in ["development", "extension"]:
        name = name + ".parquet"
        src = pl.scan_parquet(root / "data" / name)
        dst = folder / name
        canonical(src).sink_parquet(dst, compression="zstd")
        merged = pl.scan_parquet(dst)
        assert merged.select(pl.len()).collect().item() == src.select(pl.len()).collect().item()
        for fields in [["unique_key", "ts", "stop", "good"], ["agency", "descriptor", "descriptor_2"]]:
            assert src.select(fields).collect().equals(merged.select(fields).collect())
        assert (
            merged.filter((pl.col("agency") == "HPD") & (pl.col("complaint_type") == "Heat/Hot Water"))
            .select(pl.len())
            .collect()
            .item()
            == 0
        )


def key(s):
    return re.sub(r"[\W_]+", "", unicodedata.normalize("NFKC", str(s)).casefold())


def audit_topics(data, dest):
    dest.mkdir(exist_ok=True, parents=True)
    names = ["agency", "complaint_type", "descriptor", "descriptor_2"]
    records = []
    for part in ["development", "extension"]:
        z = pl.scan_parquet(data / f"{part}.parquet")
        records.append(
            z.group_by(names + [(pl.col("created_date") >= "2026-11-01").alias("nov")])
            .agg(pl.len().alias("n"))
            .collect()
        )
    a = pl.concat(records)
    new = canonical(a)
    assert a.drop("complaint_type").equals(new.drop("complaint_type"))
    b = a.to_pandas().fillna(
        {"agency": "∅", "complaint_type": "∅", "descriptor": "∅", "descriptor_2": "∅"}
    )
    b["canonical"] = new["complaint_type"].to_pandas().fillna("∅")
    total = []
    for j, f in enumerate(names[1:], 1):
        field = f + "_key"
        b[field] = b[f].map(key)
        group = ["agency"] + [name + "_key" for name in names[1 : j + 1]]
        pieces = b.groupby(group, dropna=False)
        mixed = pieces[f].transform("nunique") > 1
        g = b[mixed].groupby(group + [f], dropna=False)
        n = g.n.sum().to_frame("rows")
        n["nov"] = b[mixed & b.nov].groupby(group + [f]).n.sum().reindex(n.index, fill_value=0)
        if j == 1:
            n["unresolved"] = pieces.canonical.nunique().reindex(n.index.droplevel(-1)).to_numpy() > 1
            n["after"] = g.canonical.first()
        n.to_csv(dest / f"audit_{f}.csv")
        total.append([f, len(n.groupby(level=list(range(len(group))))), len(n), int(n.rows.sum())])
    candidates = []
    for agency, d in b.groupby("agency"):
        for x, y in combinations(sorted(d.canonical.unique()), 2):
            ratio = SequenceMatcher(None, key(x), key(y)).ratio()
            if ratio >= 0.84:
                candidates.append((agency, x, y, round(ratio, 3)))
    pd.DataFrame(candidates, columns=["agency", "a", "b", "score"]).to_csv(
        dest / "similar_topics.csv", index=False
    )
    summary = pd.DataFrame(total, columns=["field", "groups", "variants", "rows"])
    summary.to_csv(dest / "audit_summary.csv", index=False)
    print(summary)
    return summary


if __name__ == "__main__":
    for stage in ("development", "extension"):
        print(prepare_snapshot(local_root(), stage))
