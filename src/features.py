"""Registration, agency load, building history and simultaneous HPD requests."""

import json
import os
import time
from pathlib import Path
import numpy as np
import pandas as pd
import polars as pl
import cupy as cp
from .ensemble import zone

registration = [
    "complaint_type",
    "descriptor",
    "borough",
    "location_type",
    "open_data_channel_type",
]
areas = ["community_board", "council_district", "police_precinct"]
coords = ["latitude", "longitude"]
mix_categories = registration + areas

ZONE = zone

window = pd.Timedelta(days=28)
hour_ms = 3_600_000
clock_cols = ["hour_sin", "hour_cos", "dow_sin", "dow_cos", "weekend"]
point_cols = ["point_day", "same_point_day", "same_point_week"]
load_cols = ["arrivals_24h", "open_28d"]
speed_cols = ["type_24h", "type_7d", "borough_24h", "borough_7d"]
surge_cols = ["area_hour", "area_day", "area_surge"]
repeat_fields = ["point_mature", "point_long", "prev_age_h", "prev_open"]


def calendar_features(batch):
    X = batch[registration].copy()
    times = batch.created
    for prefix, phase in [
        ("hour", (times.dt.hour + times.dt.minute / 60) / 24),
        ("dow", times.dt.day_of_week / 7),
    ]:
        X[prefix + "_sin"] = np.sin(2 * np.pi * phase)
        X[prefix + "_cos"] = np.cos(2 * np.pi * phase)
    X["weekend"] = times.dt.day_of_week.ge(5).astype(int)
    return X


def weekly_clock(times):
    hour = times.dt.hour + times.dt.minute / 60
    dow = times.dt.dayofweek
    # Ближайшее 08:00 с понедельника по пятницу, по местным часам.
    delta = np.where((dow < 5) & (hour <= 8), 0, np.where(dow >= 4, 7 - dow, 1))
    return pd.DataFrame(
        {"week_hour": dow * 24 + times.dt.hour, "until_weekday_8": delta * 24 + 8 - hour},
        index=times.index,
    )


def agency_load(stream, query):
    starts = stream.start
    expiry = starts + window
    exits = stream.end.where(stream.end < expiry, expiry).sort_values()
    before = starts.searchsorted(query, side="left")
    arrivals = before - starts.searchsorted(query - pd.Timedelta(hours=24), side="left")
    opened = before - exits.searchsorted(query, side="left")
    return pd.DataFrame({"arrivals_24h": arrivals, "open_28d": opened}, index=query.index)


def daily_features(day, batch, stream):
    left, right = stream.start.searchsorted([day - window, day])
    past = stream.iloc[left:right]
    observed_end = past.end.where(past.end < day)
    age = (day - past.start).dt.total_seconds() / 3600
    open_mask = observed_end.isna()
    done = past.loc[~open_mask]
    routes = done.groupby(["complaint_type", "agency"], observed=True).size().unstack(fill_value=0)
    likely = batch.complaint_type.astype("string").map(routes.idxmax(axis=1).astype("string"))
    likely = likely.fillna(done.agency.mode().iloc[0])
    output = pd.DataFrame(index=batch.index)

    mature = age.gt(168)
    cohort = past.loc[mature, ["complaint_type", "borough"]].copy()
    elapsed = (observed_end.loc[mature] - past.start.loc[mature]).dt.total_seconds() / 3600
    cohort["type_24h"] = elapsed.le(24).astype(int)
    cohort["type_7d"] = elapsed.le(168).astype(int)
    rates = cohort.groupby("complaint_type", observed=True)[speed_cols[:2]].mean()
    district = cohort.groupby(["complaint_type", "borough"], observed=True)
    matches = pd.MultiIndex.from_frame(batch[["complaint_type", "borough"]])
    totals = district[speed_cols[:2]].sum().reindex(matches, fill_value=0)
    sizes = district.size().reindex(matches, fill_value=0).to_numpy()
    for col, local_col in zip(speed_cols[:2], speed_cols[2:]):
        prior = batch.complaint_type.astype("string").map(rates[col]).fillna(cohort[col].mean())
        output[col] = prior
        output[local_col] = (totals[col].to_numpy() + 30 * prior) / (sizes + 30)
    output["likely_agency"] = likely
    return output


def wf_agency_features(events, since=None):
    if since is None:
        since = pd.Timestamp("2024-05-01", tz=ZONE)
    queries = events.loc[events.start.ge(since), ["start", "complaint_type", "borough"]]
    # На начало дня берём только закрытия, известные до полуночи.
    daily = pd.concat(
        [
            daily_features(day, batch, events)
            for day, batch in queries.groupby(queries.start.dt.normalize())
        ]
    )
    assert daily.index.equals(queries.index) and daily.likely_agency.notna().all()
    assigned = daily.likely_agency.reindex(events.index)
    pieces = []
    for agency, sample in daily.groupby("likely_agency", observed=True):
        history = events.loc[assigned.eq(agency).fillna(False)]
        t = queries.start.loc[sample.index]
        base = agency_load(history, t)
        right = history.start.searchsorted(t)
        counts = {
            h: right - history.start.searchsorted(t - pd.Timedelta(hours=h))
            for h in [1, 6, 24, 72, 672]
        }
        np.testing.assert_array_equal(counts[24], base.arrivals_24h)
        usual = (counts[672] - counts[72]) / 25
        for h in [1, 6, 24, 72]:
            base[f"relative_{h}h"] = (counts[h] + 1) / (usual * h / 24 + 1)
        base["share_open_28d"] = base.open_28d / np.maximum(counts[672], 1)
        pieces.append(base)
    output = daily[speed_cols].join(pd.concat(pieces), validate="one_to_one")
    assert output.notna().all().all() and output.share_open_28d.between(0, 1).all()
    return output


def past_counts(keys, windows, stream):
    known = keys.notna().all(axis=1)
    groups = keys.loc[known].groupby(list(keys.columns), observed=True, sort=False).ngroup()
    elapsed = (stream.start.loc[known] - stream.start.iloc[0]) // pd.Timedelta(milliseconds=1)
    stride = int(elapsed.max()) + max(windows) * 3_600_000 + 1
    stamps = groups.to_numpy(dtype=np.int64) * stride + elapsed.to_numpy(dtype=np.int64)
    ordered = np.sort(stamps)
    before = np.searchsorted(ordered, stamps, side="left")
    counts = {}
    for hours_back in windows:
        left = np.searchsorted(ordered, stamps - hours_back * 3_600_000, side="left")
        counts[hours_back] = before - left
    return pd.DataFrame(counts, index=groups.index).reindex(stream.index)


def active_at_point(stream, positions, step_keys):
    # Внутри точки обрабатываем регистрации по времени. Истечение окна и закрытие
    # удаляют заявку только со следующего момента после события.
    from collections import deque, Counter

    known = positions.notna().all(axis=1)
    group = positions.loc[known].groupby(list(positions), sort=False).ngroup()
    log = stream.loc[known]
    begin = ((log.start - log.start.min()) // pd.Timedelta(milliseconds=1)).to_numpy()
    finish = (
        (log.end.fillna(log.start.max()) - log.start.min()) // pd.Timedelta(milliseconds=1)
    ).to_numpy()
    expiry = np.minimum(finish, begin + 7 * 86400000)
    topics, sites = log.complaint_type.cat.codes.to_numpy(), group.to_numpy()
    order = np.argsort(sites, kind="stable")
    exits = np.lexsort((expiry, sites))
    values = np.full((len(group), 3), np.nan)
    left = right = 0
    for pos, i in enumerate(order):
        if pos == 0 or sites[i] != sites[order[pos - 1]]:
            left = right = pos
            counts, queues = Counter(), {}
        t, topic = begin[i], topics[i]
        while right < pos and begin[order[right]] < t:
            j = order[right]
            counts[topics[j]] += 1
            queues.setdefault(topics[j], deque()).append(j)
            right += 1
        while left < right and expiry[exits[left]] < t:
            counts[topics[exits[left]]] -= 1
            left += 1
        values[i, 0] = right - left - counts[topic]
        values[i, 1] = counts[topic]
        if counts[topic]:
            q = queues[topic]
            while expiry[q[0]] < t:
                q.popleft()
            values[i, 2] = (t - begin[q[0]]) / 3600000
    cols = ["other_open_7d", "same_open_7d", "oldest_same_h"]
    return pd.DataFrame(values, index=group.index, columns=cols).reindex(step_keys)


def cohort_stats(
    keys,
    horizon=72,
    width=28 * 24,
    previous=False,
    *,
    stream,
    gate_ids,
    gate_ms,
    gate_span,
    gate_elapsed,
):
    assert 0 < horizon < width <= 28 * 24
    group = keys.groupby(list(keys), observed=True, sort=False).ngroup()
    rows = np.flatnonzero(group.notna().to_numpy())
    tags = group.iloc[rows].to_numpy(dtype=np.int64)
    assert (int(tags.max()) + 1) * gate_span < np.iinfo(np.int64).max
    stamps = tags * gate_span + gate_ms[rows]
    order = np.argsort(stamps, kind="stable")
    timeline = stamps[order]
    left = timeline.searchsorted(stamps - width * hour_ms)
    right = timeline.searchsorted(stamps - horizon * hour_ms)
    exceeds = ~(gate_elapsed[rows[order]] <= horizon)
    total = np.r_[0, np.cumsum(exceeds)]
    result = pd.DataFrame(
        {"n": right - left, "slow": total[right] - total[left]}, index=stream.index[rows]
    )
    if previous:
        before = timeline.searchsorted(stamps)
        prev = rows[order[np.maximum(before - 1, 0)]]
        age = (gate_ms[rows] - gate_ms[prev]) / hour_ms
        result["prev_age_h"] = np.where(before > left, age, np.nan)
        result["prev_open"] = np.where(before > left, ~(gate_elapsed[prev] < age), np.nan)
    return result.reindex(gate_ids)


def wf_point_features(events):
    # Одинаковые время и координаты не дают доступа к другим заявкам того же момента.
    xy = events[coords].round(4)
    point_type = xy.assign(complaint_type=events.complaint_type)
    out = active_at_point(events, xy, events.index)
    out["point_day"] = past_counts(xy, [24], events)[24]
    out[point_cols[1:]] = past_counts(point_type, [24, 168], events)
    area = past_counts(events[["police_precinct", "complaint_type"]], [1, 24, 168], events)
    out["area_hour"], out["area_day"] = area[1], area[24]
    out["area_surge"] = (area[24] + 1) / ((area[168] - area[24]) / 6 + 1)
    elapsed = ((events.start - events.start.iloc[0]) // pd.Timedelta(milliseconds=1)).to_numpy()
    durations = (events.end - events.start).dt.total_seconds().to_numpy() / 3600
    history = cohort_stats(
        point_type,
        previous=True,
        stream=events,
        gate_ids=events.index,
        gate_ms=elapsed,
        gate_span=int(elapsed.max()) + 672 * hour_ms + 1,
        gate_elapsed=durations,
    )
    history.columns = repeat_fields
    assert (out.same_open_7d.fillna(0) <= out.same_point_week.fillna(0)).all()
    return out.join(history, validate="one_to_one")


def fx_parcel(events, parcel):
    keys = parcel.to_frame("lot")
    topic = keys.assign(topic=events.complaint_type)
    out = past_counts(keys, [24, 672], events)
    out.columns = ["lot_day", "lot_month"]
    out[["lot_same_week", "lot_same_month"]] = past_counts(topic, [168, 672], events)
    # Берём предыдущую заявку по тому же вопросу и долю долгих в зрелой когорте.
    ms = ((events.start - events.start.iloc[0]) // pd.Timedelta(milliseconds=1)).to_numpy()
    elapsed = (events.end - events.start).dt.total_seconds().to_numpy() / 3600
    history = cohort_stats(
        topic,
        previous=True,
        stream=events,
        gate_ids=events.index,
        gate_ms=ms,
        gate_span=int(ms.max()) + 672 * hour_ms + 1,
        gate_elapsed=elapsed,
    )
    out["lot_last_age"] = history.prev_age_h
    out["lot_last_open"] = history.prev_open
    out["lot_slow"] = (history.slow + 1) / (history.n + 2)
    out["lot_mature"] = history.n
    active = active_at_point(events, keys, events.index)
    out[["lot_other_open", "lot_same_open", "lot_oldest"]] = active
    assert (out.lot_same_open.fillna(0) <= out.lot_same_week.fillna(0)).all()
    return out.astype("float32")


pressure = ["relative_1h", "relative_6h", "relative_24h", "relative_72h", "share_open_28d"]


def predictors(ids, wf_log, wf_points, wf_agency):
    batch = wf_log.loc[ids, registration + ["start"]].rename(columns={"start": "created"})
    parts = [
        calendar_features(batch),
        wf_agency.loc[ids, load_cols],
        wf_log.loc[ids, areas],
        wf_points.loc[ids, point_cols + surge_cols],
        wf_agency.loc[ids, speed_cols],
        weekly_clock(batch.created),
        wf_points.loc[ids, ["other_open_7d", "same_open_7d", "oldest_same_h"] + repeat_fields],
    ]
    return pd.concat(parts, axis=1)


def build_year(yr):
    t = pd.Timestamp(f"{yr}-01-01", tz=ZONE)
    lo = int((t - pd.Timedelta(days=61)).timestamp())
    hi = int((t + pd.DateOffset(years=1)).timestamp())
    e = (
        pl.scan_parquet("raw.parquet")
        .filter(pl.col("ts").is_between(lo, hi, closed="left"))
        .select(["ts", "stop", "agency", "bbl"] + registration + areas + coords)
        .collect()
        .to_pandas()
    )
    for col in ["agency"] + registration + areas:
        if col in areas:
            e[col] = e[col].mask(e[col].str.contains("unknown|unspecified", case=False, na=False))
        e[col] = e[col].fillna("Не указано").astype("category")
        if col in areas:
            e[col] = e[col].mask(e[col] == "Не указано")
    for col in coords:
        e[col] = pd.to_numeric(e[col], errors="coerce")
    e.loc[~(e.latitude.between(40.45, 40.95) & e.longitude.between(-74.30, -73.65)), coords] = np.nan
    e["start"] = pd.to_datetime(e.ts, unit="s", utc=True).dt.tz_convert(ZONE)
    e["end"] = pd.to_datetime(e.stop.where(e.stop >= e.ts), unit="s", utc=True).dt.tz_convert(ZONE)
    lot = e.bbl.where(e.bbl.str.fullmatch("[1-5][0-9]{9}", na=False))
    print(yr, len(e), time.ctime())
    ids = e.index[e.start >= t]
    points = wf_point_features(e)
    lots = fx_parcel(e, lot)
    print(yr, "points", time.ctime())
    loads = wf_agency_features(
        e, max(t - pd.Timedelta(days=30), e.start.iloc[0].normalize() + pd.Timedelta(days=8))
    ).reindex(e.index)
    out = pd.concat(
        [predictors(ids, e, points, loads), lots.loc[ids], loads.loc[ids, pressure]], axis=1
    )
    for k in out:
        if k in mix_categories:
            out[k] = out[k].astype("string").fillna("Не указано")
        else:
            out[k] = out[k].astype(np.float32)
    out.to_parquet(f"AY{yr}.tmp", index=False)
    Path(f"AY{yr}.tmp").replace(f"AY{yr}.parquet")
    print(yr, "done", time.ctime())


def store(table, path):
    X = np.lib.format.open_memmap(
        path + ".npy", mode="w+", dtype="float32", shape=table.shape, fortran_order=True
    )
    cats = []
    for j, k in enumerate(table.columns):
        col = table[k]
        if col.dtype == pl.String:
            cats.append(j)
            v = col.fill_null("missing")
            X[:, j] = v.cast(pl.Enum(v.unique().sort().to_list())).to_physical().to_numpy()
        else:
            X[:, j] = col.to_numpy()
    X.flush()
    Path(path + ".json").write_text(json.dumps(dict(names=table.columns, cats=cats), indent=2))
    print("ready", path, X.shape, time.ctime())


def registration_matrix(first_year=None):
    raw = pl.scan_parquet("raw.parquet")
    if first_year is not None:
        raw = raw.filter(pl.col("created_date") >= f"{first_year}-01-01")
    x = raw.select(
        pl.col("unique_key").cast(pl.Int64),
        "ts",
        "stop",
        "good",
        pl.col("descriptor_2").is_not_null().alias("present"),
        "agency",
        "complaint_type",
    ).collect()
    x.write_parquet("aids.parquet")
    more = [
        "descriptor_2",
        "incident_zip",
        "address_type",
        "city",
        "vehicle_type",
        "bridge_highway_name",
        "bridge_highway_direction",
        "road_ramp",
        "bridge_highway_segment",
    ]
    la = pl.col("latitude").cast(pl.Float64, strict=False)
    lo = pl.col("longitude").cast(pl.Float64, strict=False)
    pos = la.is_between(40.45, 40.95) & lo.is_between(-74.30, -73.65)
    c = pl.from_epoch("ts", time_unit="s").dt.replace_time_zone("UTC").dt.convert_time_zone(ZONE).dt
    data = raw.select(
        mix_categories
        + more
        + [
            pl.when(pos).then(la).alias("lat"),
            pl.when(pos).then(lo).alias("lon"),
            (c.weekday() - 1).alias("weekday"),
            c.hour().alias("hour"),
            c.month().alias("month"),
            c.day().alias("day"),
            (c.ordinal_day() // 7).alias("week"),
        ]
    ).collect()
    store(data, "DX")
    yearly = sorted(Path(".").glob("AY*.parquet"))
    if len(yearly) != int(os.environ["NYEARS"]):
        raise ValueError("Incomplete yearly feature matrices")
    a = pl.read_parquet(yearly)
    assert len(a) == len(x)
    assert a["complaint_type"].equals(x["complaint_type"].fill_null("Не указано"))
    store(a, "AX")


def building_history():
    print("start", time.ctime(), cp.cuda.runtime.getDeviceProperties(0)["name"], flush=True)
    a = pd.read_parquet(
        "raw.parquet",
        columns=[
            "unique_key",
            "ts",
            "stop",
            "complaint_type",
            "descriptor",
            "descriptor_2",
            "bbl",
            "borough",
            "good",
        ],
    )
    ids = a.unique_key.to_numpy(dtype=np.int64)
    ix = np.flatnonzero(a.good.to_numpy())
    assert a.ts.is_monotonic_increasing and a.ts.min() > 0
    print(len(a), len(ix), flush=True)
    t = a.ts.to_numpy()
    stop = a.stop.to_numpy()
    elapsed = np.where(stop >= t, (stop - t) / 3600, 1e6)
    arr = cp.asarray(t)
    dur = cp.asarray(elapsed)
    # All prior registrations, not just the retained labels. Every history ends strictly before intake.
    features = {}

    def put(k, w):
        features[k] = (
            cp.asnumpy(w).astype("float32")[ix]
            if isinstance(w, cp.ndarray)
            else np.asarray(w, dtype=np.float32)[ix]
        )

    def rolling(key, group, place=False):
        codes = cp.asarray(pd.factorize(group)[0], dtype=cp.int64)
        assert int(codes.min()) >= 0
        stride = 400000000
        query = codes * stride + arr - int(t[0]) + 365 * 86400
        assert t[-1] - t[0] + 365 * 86400 < stride
        order = cp.argsort(query)
        stamps = query[order]
        j = cp.searchsorted(stamps, query, side="left")
        if place:
            last = order[cp.maximum(j - 1, 0)]
            age = (query - stamps[cp.maximum(j - 1, 0)]) / 3600
            prev = (j > 0) & (age > 0) & (age <= 2160)
            put(key + "_age", cp.where(prev, age, -1))
            put(key + "_open", prev & (dur[last] >= age))
            put(key + "_prev_time", cp.where(prev & (dur[last] < age), dur[last], -1))
            for w in [24, 168, 672]:
                put(key + "_n" + str(w), j - cp.searchsorted(stamps, query - 3600 * w))
            return

        def agg(s, left, right):
            cum = cp.concatenate([cp.zeros(1), cp.cumsum(s[order], dtype=cp.float64)])
            return cum[right] - cum[left]

        for lag, span in [(168, 28), (1800, 180)]:
            r = cp.searchsorted(stamps, query - 3600 * lag)
            l = cp.searchsorted(stamps, query - 3600 * (lag + 24 * span))
            n = r - l
            put(key + "_support" + str(lag), n)
            if lag == 168:
                for th in [1, 24, 168]:
                    put(key + "_fast" + str(th), agg(dur <= th, l, r) / cp.maximum(n, 1))
                incoming = j - cp.searchsorted(stamps, query - 86400)
                put(key + "_arrivals", incoming)
                put(key + "_surge", (incoming + 1) / (1 + n / span))
            else:
                good = (dur > 0) & (dur <= 1800)
                count = agg(good, l, r)
                put(
                    key + "_mean",
                    cp.where(
                        count >= 15, agg(cp.where(good, dur, 0), l, r) / cp.maximum(count, 1), cp.nan
                    ),
                )
                put(
                    key + "_late",
                    cp.where(count >= 15, agg(good & (dur > 720), l, r) / cp.maximum(count, 1), cp.nan),
                )
        print("history", key, time.ctime())

    topic = a.complaint_type.fillna("?")
    desc = a.descriptor.fillna("?")
    extra = a.descriptor_2.fillna("?")
    detail = topic + "|" + desc + "|" + extra
    rolling("type", topic)
    rolling("district", topic + "|" + a.borough.fillna("?"))
    rolling("detail", detail)
    lot = a.bbl.where(a.bbl.str.fullmatch("[1-5][0-9]{9}", na=False), "id" + a.unique_key)
    rolling("parcel", lot, True)
    rolling("repeat", lot + "|" + detail, True)
    # Collapse intake rows by lot + second. All issues are assumed available at registration.
    bundle = a.groupby([lot, a.ts], sort=False).ngroup().to_numpy()
    put("size", np.bincount(bundle)[bundle])
    for v, xs in {
        "heat": topic.eq("HEAT/HOT WATER"),
        "pests": desc.eq("PESTS"),
        "mold": desc.eq("MOLD"),
        "leak": topic.eq("WATER LEAK"),
        "heavy": desc.eq("HEAVY FLOW"),
        "safety": topic.eq("SAFETY"),
        "door": topic.eq("DOOR/WINDOW"),
        "paint": topic.eq("PAINT/PLASTER"),
        "plumbing": topic.eq("PLUMBING"),
        "electric": topic.eq("ELECTRIC"),
        "danger": extra.isin(
            ["NO WATER", "COLLAPSING OR FALLING", "ENTIRE APARTMENT", "ENTIRE BUILDING"]
        ),
    }.items():
        z = xs.to_numpy(dtype=np.int8)
        put("other_" + v, np.bincount(bundle, weights=z)[bundle] > z)
    result = pd.DataFrame(features)
    result["unique_key"] = ids[ix]
    result.to_parquet("history.parquet", index=False, compression="zstd")
    print("ready", result.shape, time.ctime(), flush=True)


C = [
    "complaint_type",
    "descriptor",
    "descriptor_2",
    "open_data_channel_type",
    "community_board",
    "incident_zip",
    "latitude",
    "longitude",
    "borough",
    "location_type",
    "police_precinct",
]


def history_matrix():
    print("start", time.ctime(), flush=True)
    a = (
        pl.scan_parquet("raw.parquet")
        .filter(pl.col("good"))
        .select(["unique_key", "ts", "stop", "agency", "bbl", *C])
        .collect()
    )
    y = a.select([pl.col("unique_key").cast(pl.Int64), "ts", "stop"])
    z = pl.read_parquet("history.parquet")
    assert y["unique_key"].equals(z["unique_key"])
    z = z.drop("unique_key")
    t = pd.to_datetime(a["ts"].to_numpy(), unit="s", utc=True).tz_convert("America/New_York")
    h = t.hour + t.minute / 60
    d = t.dayofweek
    calendar = {
        "weekday": d,
        "hour": h,
        "weekhour": d * 24 + h,
        "month": t.month,
        "weekend": d >= 5,
        "minute": t.minute,
        "until_morning": np.where((d < 5) & (h <= 8), 0, np.where(d >= 4, 7 - d, 1)) * 24 + 8 - h,
    }
    cols = C + list(calendar) + z.columns
    assert len(cols) == 69, len(cols)
    X = np.lib.format.open_memmap(
        "X.npy", mode="w+", dtype="float32", shape=(len(a), len(cols)), fortran_order=True
    )

    def codes(k):
        v = a[k].str.strip_chars().replace("", None)
        return (
            v.cast(pl.Enum(v.drop_nulls().unique().sort().to_list()))
            .to_physical()
            .cast(pl.Int32)
            .fill_null(-1)
            .to_numpy()
        )

    cats = []
    for j, k in enumerate(cols):
        if k in ["latitude", "longitude"]:
            X[:, j] = a[k].cast(pl.Float64, strict=False).round(3).to_numpy()
        elif k in C:
            cats.append(j)
            X[:, j] = codes(k)
        elif k in calendar:
            X[:, j] = calendar[k]
        else:
            X[:, j] = z[k].to_numpy()
    X.flush()
    Path("columns.json").write_text(json.dumps(dict(names=cols, cats=cats), indent=2))
    ag = cp.asarray(codes("agency"))
    topic = cp.asarray(X[:, 0], dtype=cp.int64)
    lot = cp.asarray(
        a["bbl"]
        .str.strip_chars()
        .str.extract("^([1-5][0-9]{9})$", 1)
        .cast(pl.Int64)
        .fill_null(0)
        .to_numpy()
    )
    ts = cp.asarray(a["ts"].to_numpy())
    order = cp.lexsort(cp.stack([ts, lot, ag, topic]))
    u, v = order[1:], order[:-1]
    same = (
        (lot[u] > 0) & (lot[u] == lot[v]) & (ag[u] == ag[v]) & (topic[u] == topic[v]) & (ts[u] == ts[v])
    )
    reg = cp.ones(len(a), dtype=cp.bool_)
    reg[u[same]] = False
    y.with_columns(
        pl.Series("reg", cp.asnumpy(reg)), pl.Series("topic", cp.asnumpy(topic))
    ).write_parquet("ids.parquet")
    print("ready", X.shape, time.ctime(), flush=True)


cap = 6480000


def temporal_features(key="d365"):
    print("begin", key, cp.cuda.runtime.getDeviceProperties(0)["name"], time.ctime())
    raw = pl.read_parquet("raw.parquet", columns=["ts", "stop", "complaint_type", "good", "unique_key"])
    f = raw.filter(pl.col("good"))
    t = f["ts"].to_numpy()
    end = f["stop"].to_numpy()
    # The matrix also includes forecast rows for which no duration is available.
    final_midnight = int(
        (pd.Timestamp(os.environ["LAST_DAY"], tz=zone) + pd.DateOffset(days=1)).timestamp()
    )
    mature = t + cap < final_midnight
    assert np.all(t[:-1] <= t[1:]) and 0 < (end - t)[mature].min() and (end - t)[mature].max() <= cap
    end = np.where(mature, end, t + 1)
    typ = raw["complaint_type"].fill_null("∅").cast(pl.Categorical).to_physical().cast(pl.Int64)
    T = cp.asarray(typ.filter(raw["good"]).to_numpy())
    G = int(typ.max()) + 1
    y = cp.asarray(end - t)
    z = T * (cap + 1) + y
    days = pd.date_range("2023-06-01", os.environ["LAST_DAY"], tz=zone, freq="D")
    seasonal = key == "season"
    if seasonal:
        all_t = raw["ts"].to_numpy()
        tags = cp.asarray(typ.to_numpy())
    names = ["support", "median_h", "mean_h", "p7", "p30"] + (
        ["prior_load", "load_ratio", "sin", "cos"] if seasonal else []
    )
    mat = cp.full((len(t), len(names)), cp.nan, dtype="float32")
    for j, day in enumerate(days):
        o = int(day.timestamp())
        a, b = t.searchsorted([o, int((day + pd.DateOffset(days=1)).timestamp())])
        if seasonal:
            center = day - pd.DateOffset(years=1)
            lo = int((center - pd.DateOffset(days=14)).timestamp())
            hi = int((center + pd.DateOffset(days=14)).timestamp())
        else:
            hi = o - cap
            lo = hi - int(key[1:]) * 86400
        assert hi + cap <= o
        l, r = t.searchsorted([lo, hi])
        assert int(t[r - 1]) + cap < o <= t[a]
        # Fully mature cohorts only. No same-day outcomes contribute.
        g = T[l:r]
        d = y[l:r]
        n = cp.bincount(g, minlength=G)
        ordered = cp.sort(z[l:r])
        stop = cp.cumsum(n)
        med = (
            (ordered[(stop - 1 - n // 2).clip(0)] % (cap + 1))
            + (ordered[(stop - 1 - (n - 1) // 2).clip(0)] % (cap + 1))
        ) / 7200
        avg = cp.bincount(g, weights=d.astype("float64"), minlength=G) / cp.maximum(n, 1) / 3600
        rates = [
            cp.bincount(g, weights=(d > h * 3600).astype("float64"), minlength=G) / cp.maximum(n, 1)
            for h in (168, 720)
        ]
        vals = [n] + [cp.where(n >= 15, x, cp.nan) for x in [med, avg, *rates]]
        if seasonal:
            u, v, i, k = all_t.searchsorted(
                [lo, hi, int((day - pd.DateOffset(days=28)).timestamp()), o]
            )
            older = cp.bincount(tags[u:v], minlength=G)
            recent = cp.bincount(tags[i:k], minlength=G)
            phase = 2 * np.pi * (day.dayofyear - 1) / (366 if day.is_leap_year else 365)
            vals.extend(
                [
                    older,
                    (recent + 10) / (older + 10),
                    cp.full(G, np.sin(phase)),
                    cp.full(G, np.cos(phase)),
                ]
            )
        mat[a:b] = cp.stack(vals, axis=1)[T[a:b]]
        if j % 200 == 0:
            print(key, j, time.ctime(), flush=True)
    assert b == len(t)
    q = cp.asnumpy(mat, order="F")
    assert np.isfinite(q[t >= int(days[0].timestamp()), 0]).all()
    np.save(key + ".tmp.npy", q)
    Path(key + ".tmp.npy").replace(key + ".npy")
    print(key, names, "ready", time.ctime())


def housing_source():
    x = (
        pl.scan_parquet("raw.parquet")
        .filter(pl.col("agency") == "HPD")
        .select(
            "unique_key",
            "complaint_type",
            "descriptor",
            "descriptor_2",
            "borough",
            "location_type",
            "open_data_channel_type",
            "community_board",
            "incident_zip",
            "latitude",
            "longitude",
            "ts",
            "stop",
            "bbl",
            "good",
        )
        .collect()
    )
    z = x.to_pandas().set_index("unique_key")
    for k in z.select_dtypes(include=["object", "string"]):
        z[k] = z[k].astype("string[pyarrow]")
    z["start"] = pd.to_datetime(z.ts, unit="s", utc=True).dt.tz_convert("America/New_York")
    z["end"] = pd.to_datetime(z.stop.where(z.stop >= z.ts), unit="s", utc=True).dt.tz_convert(
        "America/New_York"
    )
    z["hours"] = ((z.stop - z.ts) / 3600).where(z.good)
    z["bbl"] = z.bbl.where(z.bbl.str.fullmatch("[1-5][0-9]{9}", na=False))
    z["parcel"] = z.bbl.fillna(pd.Series(z.index, index=z.index).astype("string") + "?")
    z["bundle"] = z.groupby(["parcel", "ts"], sort=False).ngroup()
    z.to_parquet("bundler_raw.parquet")
    print("raw", z.shape)


FIVE = ["UNSANITARY CONDITION", "PLUMBING", "PAINT/PLASTER", "DOOR/WINDOW", "WATER LEAK"]


def housing_features():
    a = pd.read_parquet("bundler_raw.parquet")
    assert a.ts.is_monotonic_increasing and a.index.is_unique
    t = a.complaint_type
    d = a.descriptor.fillna("missing")
    e = a.descriptor_2.fillna("missing")
    alert = (
        ((d == "CEILING") & (e == "COLLAPSING OR FALLING"))
        | ((d == "WATER SUPPLY") & (e == "NO WATER"))
        | ((d == "POWER OUTAGE") & e.isin(["ENTIRE APARTMENT", "ENTIRE BUILDING"]))
    )
    emergency = (
        (t == "HEAT/HOT WATER")
        | d.isin(["MOLD", "HEAVY FLOW", "SEWAGE"])
        | ((d == "DOOR") & (e == "BROKEN OR MISSING"))
        | ((t == "PAINT/PLASTER") & e.str.contains("CRACKED"))
        | (e == "SCALDING HOT WATER")
    )
    routine = d.isin(["PESTS", "SLOW LEAK", "GARBAGE/RECYCLING STORAGE"])
    a["p"] = np.select(
        [alert.to_numpy(dtype=bool), emergency.to_numpy(dtype=bool), routine.to_numpy(dtype=bool)],
        [3, 2, 0],
        default=1,
    )
    a["full"] = t + "|" + d + "|" + e
    a["paint"] = t.eq("PAINT/PLASTER")
    a["leak"] = t.eq("WATER LEAK")
    a["paint_eligible"] = a["paint"] | a.leak | d.eq("MOLD")
    a["peeling"] = e.str.contains("PEELING|FLAKING", na=False)
    a["alert"] = alert.astype(int)
    a["emergency"] = a.p.ge(2).astype(int)
    a["mass"] = a.ts // 3600
    rows = np.flatnonzero(t.isin(FIVE).to_numpy() & a.start.ge("2020-01-01").to_numpy())
    b = a.iloc[rows].copy()
    out = pd.DataFrame(index=b.index)
    labels = {}

    def put(group, name, values):
        out[name] = values
        labels.setdefault(group, []).append(name)

    for c in [
        "complaint_type",
        "descriptor",
        "borough",
        "location_type",
        "open_data_channel_type",
        "community_board",
        "incident_zip",
    ]:
        put("base", c, b[c].fillna("missing").astype("string"))
    for c in ["latitude", "longitude"]:
        put("base", c, pd.to_numeric(b[c], errors="coerce").round(3))
    put("base", "hour", b.start.dt.hour + b.start.dt.minute / 60)
    put("base", "weekday", b.start.dt.dayofweek)
    put("base", "weekend", b.start.dt.dayofweek.ge(5).astype(int))
    put("base", "week_hour", b.start.dt.hour + 24 * b.start.dt.dayofweek)
    put("detail", "extra", e.loc[b.index])
    put("detail", "problem_full", b.full)
    for c in ["p", "alert", "emergency"]:
        put("priority", c, b[c])
    put("priority", "non_emergency", b.p.eq(0).astype(int))
    grouped = a.groupby("bundle", sort=False)
    size = grouped.ts.size()
    for col, val in [
        ("size", size),
        ("unique_types", grouped.complaint_type.nunique()),
        ("single", size.eq(1).astype(int)),
        ("unique_problems", grouped.full.nunique()),
    ]:
        put("size", "bundle_" + col, b.bundle.map(val))
    peak = grouped.p.max()
    for col, val in [
        ("max_priority", peak),
        ("has_emergency", peak.ge(2).astype(int)),
        ("has_immediate", peak.ge(3).astype(int)),
        ("emergency_share", grouped.emergency.mean()),
    ]:
        put("joint", "bundle_" + col, b.bundle.map(val))
    put("joint", "priority_difference", out.bundle_max_priority - b.p)
    put("joint", "other_alert", (b.bundle.map(grouped.alert.sum()) - b.alert).gt(0).astype(int))
    put("lead", "possible_paint", b.paint_eligible.astype(int))
    put("lead", "peeling", b.peeling.astype(int))
    put(
        "lead",
        "paint_leak",
        (b.bundle.map(grouped.paint.max()) & b.bundle.map(grouped.leak.max())).astype(int),
    )
    put("lead", "bundle_paint", b.bundle.map(grouped.paint_eligible.max()).astype(int))
    print("start", len(out), flush=True)
    # Disjoint time axes for each group. left endpoints exclude the entire current timestamp.
    times = a.ts.to_numpy()
    zero = times.min()
    span = 400000000
    assert times.max() - zero + 1800 * 3600 < span

    def prior(group, key, cols, mask, windows, age=False, ends=False, distinct=False):
        codes = a.groupby(cols, sort=False, dropna=False).ngroup().to_numpy(dtype=np.int64)
        query = codes[rows] * span + times[rows] - zero
        if ends:
            valid = a.hours.between(0, 1800) & a.end.lt(pd.Timestamp("2026-12-01", tz=ZONE))
            source = (a.end[valid].astype("datetime64[ns, UTC]").astype("int64") // 10**9).to_numpy()
            selected = np.flatnonzero(valid)
            if distinct:
                # Count distinct parcels with a closure in [t-48h, t) via merged active windows.
                p = pd.DataFrame(dict(g=codes[selected], k=a.parcel.to_numpy()[selected], s=source))
                p = p.sort_values(["g", "k", "s"])
                same = p.g.eq(p.g.shift()) & p.k.eq(p.k.shift())
                st = p.g.to_numpy() * span + p.s.to_numpy() - zero
                left = np.sort(st[(~same | (p.s.diff() > 172800)).to_numpy()])
                right = np.sort(
                    st[(~same.shift(-1, fill_value=False) | (p.s.shift(-1) - p.s > 172800)).to_numpy()]
                    + 172800
                )
                put(group, key, np.searchsorted(left, query) - np.searchsorted(right, query))
                return
            hist = np.sort(codes[selected] * span + source - zero)
        else:
            hist = np.sort((codes * span + times - zero)[mask])
        i = np.searchsorted(hist, query)
        for hours in windows:
            put(group, key + str(hours), i - np.searchsorted(hist, query - hours * 3600))
        if age:
            delta = (query - hist[(i - 1).clip(0)]) / 3600
            put(group, key + "_age", np.where((i > 0) & (delta > 0) & (delta <= 720), delta, 721))

    allmask = np.ones(len(a), bool)
    prior("base", "lot", ["parcel"], allmask, [24, 168, 672], True)
    prior("base", "same_lot", ["parcel", "complaint_type"], allmask, [24, 168, 672], True)
    prior("base", "topic", ["complaint_type"], allmask, [24, 168])
    prior("base", "area", ["community_board"], allmask, [24, 168])
    prior("history", "prior_urgent", ["parcel"], a.alert.to_numpy() == 1, [24, 168, 672], True)
    prior("history", "prior_emerg", ["parcel"], a.emergency.to_numpy() == 1, [24, 168, 672], True)
    prior("lead", "prior_peeling", ["parcel"], a.peeling.to_numpy(dtype=bool), [672, 2160], True)
    for geo in ["community_board", "incident_zip"]:
        prior("zone", geo + "_closed", ["%s" % geo], None, [24, 168, 672], True, True)
        prior("zone", geo + "_distinct48", [geo], None, [], ends=True, distinct=True)
        put(
            "zone",
            geo + "_surge",
            (out[geo + "_closed24"] + 1)
            / ((out[geo + "_closed672"] - out[geo + "_closed24"]) / 27 + 1),
        )
    # Target summaries as of the first of each month, using only fully matured 75 day cohorts.
    full = a.full.to_numpy()
    mat = pd.DataFrame(index=b.index, columns=["med_full", "long_rate_full"], dtype=float)
    for date in pd.date_range("2020-01-01", os.environ["LAST_MONTH"], freq="MS", tz=ZONE):
        mask = (a.start < date - pd.Timedelta(hours=1800)) & a.hours.between(0, 1800) & t.isin(FIVE)
        if not mask.any():
            continue
        assert a.end[mask].max() < date
        codes, keys = pd.factorize(full[mask])
        c = cp.asarray(codes)
        ys = cp.asarray(a.hours[mask].to_numpy())
        n = cp.bincount(c)
        end = n.cumsum()
        ordered = ys[cp.lexsort(cp.stack([ys, c]))]
        md = (ordered[end - 1 - n // 2] + ordered[end - 1 - (n - 1) // 2]) / 2
        rate = cp.bincount(c, weights=(ys > 720).astype(float)) / n
        vals = cp.asnumpy(cp.where(n[:, None] >= 25, cp.stack([md, rate], axis=1), cp.nan))
        take = b.start.between(date, date + pd.DateOffset(months=1), inclusive="left")
        mat.loc[take, :] = pd.DataFrame(vals, index=keys).reindex(b.full[take]).to_numpy()
    for name in mat:
        put("detail", name, mat[name])
    out.to_parquet("bundler_X.parquet")
    b[["start", "hours", "complaint_type", "bundle"]].to_parquet("bundler_y.parquet")
    Path("bundler_labels.json").write_text(json.dumps(labels))
    print("matrix", out.shape, flush=True)


def housing_history(kind):
    """Use a separate process for each group so large intermediate arrays can be released."""
    a = pd.read_parquet("bundler_raw.parquet")
    t = a.complaint_type
    d = a.descriptor.fillna("missing")
    e = a.descriptor_2.fillna("missing")
    a["full"] = t + "|" + d + "|" + e
    b = pd.read_parquet("bundler_y.parquet")
    rows = a.index.get_indexer(b.index)
    assert min(rows) >= 0 and a.index.is_unique and a.ts.is_monotonic_increasing
    assert a.iloc[rows].start.equals(b.start)
    ts = a.ts.to_numpy()
    end = (
        a.end.fillna(pd.Timestamp("2099-01-01", tz=zone)).astype("datetime64[ns, UTC]").astype("int64")
        // 10**9
    ).to_numpy()
    end = np.where(end >= ts, end, 5000000000)

    def save(tag, cols):
        x = pd.DataFrame(cols, index=b.index)
        assert x.columns.is_unique and not x.isna().all().any()
        print(tag, x.shape, flush=True)
        x.to_parquet(tag + ".parquet", compression="zstd")

    def issues():
        cols = {}
        # Vocabulary frozen using records before the first training month.
        for key, s in [("topic", t), ("kind", t + "|" + d), ("detail", a.full)]:
            vocab = sorted(s[a.start < "2020-04-01"].unique())
            if key == "detail":
                vocab = [
                    v
                    for v in vocab
                    if v.rsplit("|", 1)[0]
                    in set(
                        pd.Series([z.rsplit("|", 1)[0] for z in vocab])
                        .value_counts()
                        .loc[lambda x: x > 1]
                        .index
                    )
                ]
            enc, vs = pd.factorize(s)
            i = a.bundle.to_numpy()
            for v in vocab:
                match = (enc == vs.get_loc(v)).astype(np.int8)
                counts = np.bincount(i[match > 0], minlength=i.max() + 1)
                cols["other_" + key + "_" + v] = (counts[i[rows]] > match[rows]).astype("int8")
        save("issues", cols)

    def stats(y, g):
        c = cp.asarray(g)
        n = cp.bincount(c)
        z = n.cumsum()
        v = y[cp.lexsort(cp.stack([y, c]))]
        med = (v[z - 1 - n // 2] + v[z - 1 - (n - 1) // 2]) / 2
        avg = cp.bincount(c, weights=y) / n
        sd = cp.sqrt(cp.maximum(cp.bincount(c, weights=y**2) / n - avg**2, 0))
        fast = cp.bincount(c, weights=(y <= 72).astype(float)) / n
        slow = cp.bincount(c, weights=(y > 720).astype(float)) / n
        return cp.stack([n, med, fast, slow, sd], axis=1)

    def history():
        pairs = {}
        for name, cond in dict(
            mold=d.eq("MOLD"),
            pests=d.eq("PESTS"),
            heavy=d.eq("HEAVY FLOW"),
            wall=d.eq("WALL"),
            door=d.eq("DOOR"),
            safety=t.eq("SAFETY"),
            electric=t.eq("ELECTRIC"),
            heat=t.eq("HEAT/HOT WATER"),
            ceiling=d.eq("CEILING"),
            leak=t.eq("WATER LEAK"),
            wateroff=e.eq("NO WATER"),
        ).items():
            pairs["has_" + name] = cond.groupby(a.bundle).transform("max").iloc[rows].astype("int8")
        for c1, c2 in [
            ("mold", "pests"),
            ("heavy", "wall"),
            ("door", "safety"),
            ("heavy", "ceiling"),
            ("leak", "electric"),
            ("mold", "leak"),
            ("heat", "wateroff"),
        ]:
            pairs[c1 + "_" + c2] = pairs["has_" + c1] * pairs["has_" + c2]
        # Order independent hash of the unique problems in the registration, with focal problem.
        for col, what in [("descriptors", t + "|" + d), ("details", a.full)]:
            labels = pd.util.hash_pandas_object(what, index=False)
            keys = pd.DataFrame({"u": a.bundle, "h": labels}).drop_duplicates().groupby("u").h.sum()
            a[col] = a.bundle.map(keys).astype("uint64") + labels
        a["zone_topic"] = a.community_board.fillna("missing") + "|" + t
        a["lot_topic"] = a.parcel + "|" + t
        build = {}
        keys = ["descriptors", "details", "parcel", "lot_topic", "zone_topic"]
        fields = ["n", "median", "fast", "slow", "std"]
        mat = {name: np.zeros((len(b), 5)) for name in keys}
        ratios = np.zeros(len(b))
        for date in pd.date_range("2020-01-01", os.environ["LAST_MONTH"], freq="MS", tz=zone):
            before = date - pd.Timedelta(hours=1800)
            base = a.start.lt(before) & a.hours.between(0, 1800)
            if not base.any():
                continue
            assert a.end[base].max() < date
            test = np.flatnonzero(
                b.start.between(date, date + pd.DateOffset(months=1), inclusive="left")
            )
            cur = rows[test]
            for section, ks in [("pairs", keys[:2])]:
                use = base if section == "pairs" else base & a.start.ge(before - pd.Timedelta(days=180))
                src = np.flatnonzero(use)
                y = cp.asarray(a.hours.iloc[src].to_numpy())
                f, vs = pd.factorize(a.full.iloc[src])
                prior = stats(y, f)
                global_stats = stats(y, np.zeros(len(y), dtype=int))[0]
                prior = (prior * prior[:, 0:1] + global_stats * 20) / (prior[:, 0:1] + 20)
                mapping = vs.get_indexer(a.full.iloc[cur])
                backup = cp.vstack([prior, global_stats])[cp.asarray(mapping)]
                for key in ks:
                    keycodes, keys_train = pd.factorize(a[key].iloc[src])
                    vals = stats(y, keycodes)
                    ix = cp.asarray(keys_train.get_indexer(a[key].iloc[cur]))
                    out = cp.vstack([vals, cp.zeros(5)])[ix]
                    counts = out[:, 0:1]
                    strength = 10 if section == "pairs" else 5
                    shrunk = (out[:, 1:] * counts + backup[:, 1:] * strength) / (counts + strength)
                    mat[key][test, :] = cp.asnumpy(cp.column_stack([counts, shrunk]))
                    if key == "parcel":
                        typical = prior[cp.asarray(f), 1]
                        relative = cp.log1p(y) - cp.log1p(typical)
                        rates = cp.bincount(cp.asarray(keycodes), weights=relative) / (vals[:, 0] + 5)
                        ratios[test] = cp.asnumpy(cp.append(rates, 0)[ix])
        for key in keys:
            dic = pairs if key in keys[:2] else build
            for i, name in enumerate(fields):
                dic[key + "_" + name] = mat[key][:, i]
        build["lot_relative"] = ratios
        build["relative_to_zone"] = (1 + build["lot_topic_median"]) / (1 + build["zone_topic_median"])
        save("pairs", pairs)
        save("building", build)

    if kind == "issues":
        return issues()
    if kind == "pairs":
        return history()
    if kind != "events":
        raise ValueError(kind)

    span = 400000000
    assert ts.max() - ts.min() + 2 * 2160 * 3600 < span

    def codes(keys):
        return a.groupby(keys, sort=False, dropna=False).ngroup().to_numpy(dtype=np.int64)

    def times(g, ix, vals):
        return g[ix] * span + vals[ix] - ts.min() + 2160 * 3600

    def counts(out, name, g, ix, vals, windows, age=False):
        z = np.sort(times(g, ix, vals))
        q = times(g, rows, ts)
        j = np.searchsorted(z, q)
        for h in windows:
            out[name + str(h)] = j - np.searchsorted(z, q - h * 3600)
        if age:
            gap = (q - z[(j - 1).clip(0)]) / 3600
            out[name + "age"] = np.where((j > 0) & (gap <= 2160), gap, -1)

    def active(out, name, g, ix):
        # Departure at closure or after 90 days. Both events strictly before t.
        q = times(g, rows, ts)
        st = times(g, ix, ts)
        out[name] = np.searchsorted(np.sort(st), q) - np.searchsorted(
            np.sort(st + np.minimum(end[ix] - ts[ix], 2160 * 3600)), q
        )
        assert out[name].min() >= 0

    def uniq(keys):
        return np.flatnonzero(~a.duplicated(keys))

    parcel = codes(["parcel"])
    exact = codes(["parcel", "full"])
    r = uniq(["parcel", "full", "ts"])
    idx = np.arange(len(a))

    def previous():
        z = times(exact, r, ts)
        ordering = np.argsort(z)
        j = np.searchsorted(z[ordering], times(exact, idx, ts)) - 1
        p = r[ordering[j.clip(0)]]
        gap = (ts - ts[p]) / 3600
        valid = (j >= 0) & (exact[p] == exact) & (gap <= 2160)
        assert np.all(gap[valid] > 0)
        known = valid & (end[p] < ts)
        duration = (end[p] - ts[p]) / 3600
        since = (ts - end[p]) / 3600
        out = {}
        counts(out, "exact_", exact, r, ts, [720, 2160], True)
        active(out, "exact_pending", exact, r)
        for k, v in dict(
            previous_open=valid & ~known,
            prior_closed=known,
            prev_duration=np.where(known, duration, -1),
            since_closed=np.where(known, since, -1),
            repeat_72=known & (since <= 72),
            prior_open_30=valid & ~known & (gap <= 720),
            prior_closed_30=known & (gap <= 720),
        ).items():
            out[k] = v[rows]
        save("repeat", out)
        return known & (duration <= 72) & (since <= 72)

    def recent():
        out = {}
        closed = np.flatnonzero(end < ts.max())
        counts(out, "closed_bbl_", parcel, closed, end, [6, 24, 168], True)
        counts(out, "resolved_same_", exact, closed, end, [24, 168], True)
        temp = pd.DataFrame({"g": parcel[closed], "u": end[closed], "topic": t.iloc[closed].to_numpy()})
        reg = temp.groupby(["g", "u"], sort=False).u.transform("size").to_numpy()
        burst = closed[(reg >= 2) & ~temp.duplicated(["g", "u"]).to_numpy()]
        counts(out, "bursts_", parcel, burst, end, [6, 24, 168], True)
        distinct = np.zeros((len(rows), 2), int)
        for key in t.unique():
            cache = {}
            counts(cache, "", parcel, closed[t.iloc[closed].eq(key).to_numpy(dtype=bool)], end, [6, 24])
            for j, h in enumerate([6, 24]):
                distinct[:, j] += cache[str(h)] > 0
        out["kinds6"], out["kinds24"] = distinct.T
        danger = (
            ((d == "CEILING") & (e == "COLLAPSING OR FALLING"))
            | ((d == "WATER SUPPLY") & (e == "NO WATER"))
            | ((d == "POWER OUTAGE") & e.isin(["ENTIRE APARTMENT", "ENTIRE BUILDING"]))
            | (t == "HEAT/HOT WATER")
            | d.isin(["MOLD", "HEAVY FLOW", "SEWAGE"])
            | ((d == "DOOR") & (e == "BROKEN OR MISSING"))
            | ((t == "PAINT/PLASTER") & e.str.contains("CRACKED"))
            | (e == "SCALDING HOT WATER")
        )
        active(out, "pending_emerg", parcel, np.flatnonzero(danger))
        active(out, "pending_total", parcel, idx)
        save("recent", out)

    previous()
    recent()
