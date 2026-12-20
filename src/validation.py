"""Walk-forward baseline, anomaly experiments and tests of topic granularity."""

from pathlib import Path
import numpy as np
import pandas as pd
import polars as pl
import cupy as cp
from catboost import CatBoostRegressor, Pool
from scipy.special import expit
from .ensemble import gpu, evaluate, metrics, valid, zone, time0


def baseline(source):
    a = (
        pl.scan_parquet(source)
        .filter(pl.col("good"))
        .select(
            pl.col("unique_key").cast(pl.Int64),
            "ts",
            "stop",
            "agency",
            "complaint_type",
            pl.col("bbl")
            .str.strip_chars()
            .str.extract("^([1-5][0-9]{9})$", 1)
            .cast(pl.Int64)
            .fill_null(0)
            .alias("lot"),
        )
        .collect()
    )
    t = a["ts"].to_numpy()
    ag = gpu(a["agency"].cast(pl.Categorical).to_physical().to_numpy()).astype("int64")
    tag = gpu(
        a["complaint_type"].str.strip_chars().cast(pl.Categorical).to_physical().to_numpy()
    ).astype("int64")
    key = gpu(a["lot"].to_numpy())
    stamp = gpu(t)
    sort = cp.lexsort(cp.stack([stamp, key, ag, tag]))
    old, new = sort[:-1], sort[1:]
    same = (
        (key[new] > 0)
        & (key[new] == key[old])
        & (ag[new] == ag[old])
        & (tag[new] == tag[old])
        & (stamp[new] == stamp[old])
    )
    first = cp.ones(len(t), dtype=cp.bool_)
    first[new[same]] = False
    duration = gpu(a["stop"].to_numpy()) - stamp
    assert bool(((duration >= 1) & (duration <= 6480000)).all())
    rows = []
    stats = []
    for m in valid:
        o = pd.Timestamp(m + "-01", tz=zone)
        hi = int(o.timestamp()) - 6480000
        b, c, d = t.searchsorted(
            [hi, int(o.timestamp()), int((o + pd.DateOffset(months=1)).timestamp())]
        )
        assert t[b - 1] + 6480000 < o.timestamp()
        eligible = cp.bincount(tag[:b][first[:b]], minlength=int(tag.max()) + 1) >= 100
        tr = cp.flatnonzero(eligible[tag[:b]])
        vi = cp.flatnonzero(eligible[tag[c:d]]) + c
        # Joint sort by integer topic ID and duration in seconds.
        ordered = cp.sort(tag[tr] * 6480001 + duration[tr])
        sizes = cp.bincount(tag[tr], minlength=len(eligible))
        ends = sizes.cumsum()
        med = (
            (ordered[(ends - 1 - sizes // 2).clip(0)] % 6480001)
            + (ordered[(ends - 1 - (sizes - 1) // 2).clip(0)] % 6480001)
        ) / 7200
        idx = pd.Index(a["unique_key"].to_numpy()[cp.asnumpy(vi)], name="unique_key")
        frame = pd.DataFrame(
            {
                "y": cp.asnumpy(duration[vi] / 3600),
                "baseline": cp.asnumpy(med[tag[vi]]),
                "constant": float(cp.median(duration[tr]) / 3600),
                "month": m,
            },
            index=idx,
        )
        rows.append(frame)
        stats.append(
            [
                m,
                str(pd.Timestamp(hi, unit="s", tz="UTC").tz_convert(zone)),
                len(tr),
                int(eligible.sum()),
                d - c,
                len(vi),
            ]
        )
    return pd.concat(rows, verify_integrity=True), pd.DataFrame(
        stats, columns=["Месяц", "Обучение до, исключая", "Обучение", "Темы", "До порога", "Оценка"]
    )


def table(path):
    q = (
        pl.scan_parquet(path)
        .filter(pl.col("ts") >= time0("2024-12"))
        .select(
            "unique_key",
            "ts",
            "stop",
            "good",
            "complaint_type",
            "descriptor",
            "borough",
            "bbl",
            "open_data_channel_type",
            "agency",
        )
    )
    a = q.collect().to_pandas()
    a["unique_key"] = a.unique_key.astype("int64")
    assert a.ts.is_monotonic_increasing
    t = gpu(a.ts)
    lot = a.bbl.where(
        a.bbl.str.fullmatch("[1-5][0-9]{9}", na=False), "id" + a.unique_key.astype("string")
    )

    def index(values):
        key = gpu(pd.factorize(values.fillna("?"))[0]).astype(cp.int64) * 50000000 + t - t[0] + 3000000
        order = cp.argsort(key)
        stamps = key[order]
        return key, order, lambda h: cp.searchsorted(stamps, key - 3600 * h, side="left")

    key, order, before = index(a.complaint_type)
    a["load"] = cp.asnumpy(before(0) - before(24))
    cum = cp.r_[
        cp.zeros(1),
        cp.cumsum(
            ((gpu(a.stop) - t)[order] >= 0) & ((gpu(a.stop) - t)[order] <= 86400), dtype="float64"
        ),
    ]
    l, r = before(24 * 29), before(24)
    a["fast"] = cp.asnumpy((cum[r] - cum[l] + 1) / (r - l + 2))
    key, order, before = index(lot)
    a["lot"] = cp.asnumpy(before(0) - before(168))
    a["bundle"] = a.groupby([lot, a.ts], sort=False).ts.transform("size")
    dt = pd.to_datetime(a.ts, unit="s", utc=True).dt.tz_convert(zone)
    a["hour"] = dt.dt.hour
    a["weekday"] = dt.dt.dayofweek
    a["weekend"] = a.weekday.ge(5)
    a["independent"] = ~a.duplicated(["agency", "complaint_type", "ts", "bbl"]) | ~a.bbl.str.fullmatch(
        "[1-5][0-9]{9}", na=False
    )
    return a.set_index("unique_key")


def detect(y, topic, lot, fast):
    # Tukey fences on log duration within the training topic, then multivariate GPU k-means.
    u = cp.log1p(y).astype(cp.float64)
    group = topic.astype(cp.int64)
    n = cp.bincount(group)
    start = n.cumsum() - n
    vals = u[cp.lexsort(cp.stack([u, group]))]

    def quant(p):
        return vals[(start + cp.floor((n - 1) * p).astype("int64")).clip(0, len(u) - 1)][group]

    a, b = quant(0.25), quant(0.75)
    iqr = (u < a - 1.5 * (b - a)) | (u > b + 1.5 * (b - a))
    x = cp.column_stack([u, u - quant(0.5), cp.log1p(lot), fast]).astype("float32")
    x = (x - x.mean(0)) / x.std(0).clip(0.01)
    centers = x[cp.random.RandomState(42).permutation(len(y))[:16]].copy()
    for _ in range(20):
        d = (x * x).sum(1)[:, None] - 2 * x @ centers.T + (centers * centers).sum(1)
        j = d.argmin(1)
        size = cp.bincount(j, minlength=len(centers)).clip(1)
        centers = cp.stack(
            [cp.bincount(j, weights=q, minlength=len(centers)) / size for q in x.T], 1
        ).astype("float32")
    score = ((x - centers[j]) ** 2).sum(1)
    return iqr, score > cp.quantile(score, 0.99)


def one(a, m, r):
    o = pd.Timestamp(m + "-01", tz=zone)
    hi = o - pd.Timedelta(hours=1800)
    lo = hi - pd.DateOffset(months=3)
    tr = a[a.good & a.ts.between(lo.timestamp(), hi.timestamp(), inclusive="left")].copy()
    counts = tr[tr.independent].complaint_type.value_counts()
    tr = tr.loc[tr.complaint_type.isin(counts[counts >= 100].index)].copy()
    v = a.loc[r.index].copy()
    assert (
        tr.stop.max() < o.timestamp()
        and tr.ts.max() + 6480000 < o.timestamp()
        and v.ts.min() >= o.timestamp()
    )
    assert (
        v.good.all()
        and np.allclose((v.stop - v.ts) / 3600, r.y)
        and not tr.index.intersection(v.index).size
    )
    cat = ["complaint_type", "descriptor", "borough", "open_data_channel_type"]
    for k in cat:
        tr[k], levels = pd.factorize(tr[k], sort=True)
        v[k] = levels.get_indexer(v[k])
    features = cat + ["hour", "weekday", "weekend", "load", "fast", "lot", "bundle"]
    X = tr[features].to_numpy(dtype="float32")
    V = v[features].to_numpy(dtype="float32")
    y = gpu((tr.stop - tr.ts) / 3600)
    iqr, ml = detect(y, gpu(tr.complaint_type), gpu(tr.lot), gpu(tr.fast))
    flags = []
    for title, mask in [("IQR", iqr), ("KMeans", ml), ("Оба", iqr & ml)]:
        flags.append(
            dict(
                month=m,
                method=title,
                n=len(y),
                flag=int(mask.sum()),
                rate=float(mask.mean() * 100),
                late=float(((y > 720) & mask).sum() / max(int(mask.sum()), 1) * 100),
            )
        )

    # GPU ridge with a training-only category dictionary.
    def design(D, n):
        return cp.concatenate(
            [
                cp.eye(n, dtype="float32")[gpu(D.complaint_type) + 1],
                gpu(D[["weekend", "hour", "weekday", "fast"]].to_numpy("float32"))
                / cp.array([1, 24, 7, 1], dtype="float32"),
                cp.log1p(gpu(D[["load", "lot", "bundle"]].to_numpy("float32"))),
                cp.ones((len(D), 1), dtype="float32"),
            ],
            axis=1,
        )

    n = int(tr.complaint_type.max()) + 2
    z = design(tr, n)
    beta = cp.linalg.solve(
        (z.T @ z).astype("float64") + 10 * cp.eye(z.shape[1]), z.T @ cp.log1p(y).astype("float32")
    )
    pred = {"Ridge": cp.asnumpy(cp.expm1(design(v, n) @ beta).clip(0, 1800))}
    del z
    for name, p, depth, remove in [
        ("Анкета", 4, 7, None),
        ("Календарь", 7, 7, None),
        ("История", 11, 7, None),
        ("Без IQR", 11, 7, iqr),
        ("Без KMeans", 11, 7, ml),
        ("Глубина 6", 11, 6, None),
        ("Глубина 8", 11, 8, None),
    ]:
        keep = slice(None) if remove is None else cp.asnumpy(~remove)
        model = CatBoostRegressor(
            task_type="GPU",
            devices=str(cp.cuda.runtime.getDevice()),
            loss_function="MAE",
            leaf_estimation_method="Exact",
            iterations=240,
            learning_rate=0.085,
            depth=depth,
            random_seed=42,
            l2_leaf_reg=4,
            boosting_type="Plain",
            border_count=96,
            gpu_ram_part=0.15,
            thread_count=4,
            verbose=False,
            allow_writing_files=False,
            metric_period=40,
        )
        model.fit(Pool(X[keep, :p], cp.asnumpy(y)[keep], thread_count=4))
        assert model.get_all_params()["task_type"] == "GPU"
        pred[name] = model.predict(
            Pool(V[:, :p], thread_count=4), task_type="GPU", thread_count=4
        ).clip(0, 1800)
    return pd.DataFrame(pred, index=r.index).assign(y=r.y, month=m), flags


def run_diagnostics(root, outdir, base):
    outdir = root / "report" if outdir is None else outdir
    a = table(root / "data/development.parquet")
    out = []
    details = []
    for m in valid:
        r = base.loc[base.month.eq(m), ["y"]]
        v, d = one(a, m, r)
        out.append(v)
        details += d
        print(m, len(v), flush=True)
    pd.DataFrame(details).to_csv(outdir / "anomaly.csv", index=False)
    z = pd.concat(out, verify_integrity=True)
    z.to_parquet(outdir / "diagnostic.parquet")
    print(evaluate(z, z.columns[:-2]).round(3))


def evaluate_details(path, out, worker=0, nworkers=1):
    months = ["2023-09", "2023-10", "2025-07", "2025-08", "2025-09"]
    work = months[worker::nworkers]
    for month in work:
        o = pd.Timestamp(month + "-01", tz=zone)
        end = int((o + pd.DateOffset(months=1)).timestamp())
        hi = int(o.timestamp()) - 6480000
        lo = int((o - pd.Timedelta(hours=1800) - pd.DateOffset(months=3)).timestamp())
        q = pl.scan_parquet(path).filter(
            pl.col("good")
            & pl.col("ts").is_between(lo, end, closed="left")
            & ((pl.col("ts") < hi) | (pl.col("ts") >= int(o.timestamp())))
        )
        q = q.select(
            "unique_key",
            "agency",
            "complaint_type",
            "descriptor",
            "descriptor_2",
            "borough",
            "location_type",
            "open_data_channel_type",
            "community_board",
            "ts",
            "stop",
        )
        a = q.collect().to_pandas()
        assert a.ts.is_monotonic_increasing and a.unique_key.is_unique
        n = a.ts.searchsorted(hi)
        assert (
            a.ts.iloc[n - 1] + 6480000 < o.timestamp() <= a.ts.iloc[n]
            and a.stop.iloc[:n].max() < o.timestamp()
        )
        dates = pd.to_datetime(a.ts, unit="s", utc=True).dt.tz_convert(zone)
        y = ((a.stop - a.ts) / 3600).to_numpy()

        def encode(col):
            level, lookup = pd.factorize(col.iloc[:n], sort=True)
            return np.r_[level, lookup.get_indexer(col.iloc[n:])]

        base = np.column_stack(
            [
                encode(a[k])
                for k in [
                    "complaint_type",
                    "borough",
                    "location_type",
                    "open_data_channel_type",
                    "community_board",
                ]
            ]
            + [dates.dt.hour, dates.dt.dayofweek, dates.dt.month]
        ).astype("float32")
        raw = []
        norm = []
        changed = np.zeros(len(a), bool)
        for k in ["descriptor", "descriptor_2"]:
            field = a[k]
            label = (
                field.str.normalize("NFKC").str.strip().str.replace(r"\s+", " ", regex=True).str.upper()
            )
            # Preserve the agency and parent-topic context in the comparison.
            key = a.agency + "|" + a.complaint_type + "|"
            raw.append(encode(key + field))
            norm.append(encode(key + label))
            changed |= (field.ne(label) & a.agency.eq("HPD")).fillna(False).to_numpy(dtype=bool)
        pred = pd.DataFrame(
            {"y": y[n:], "HPD": a.agency.iloc[n:].eq("HPD").to_numpy(), "variant": changed[n:]},
            index=pd.Index(a.unique_key.iloc[n:].astype("int64"), name="unique_key"),
        )
        # Keep the no-refit spelling contrast separate from the fitted dictionary.
        methods = {"no_details": [], "one_detail": raw[:1], "both": raw, "casefold": norm}
        for seed in [42, 109]:
            for method, extra in methods.items():
                col = f"{method}_{seed}"
                x = np.asfortranarray(np.column_stack([base] + extra), dtype=np.float32)
                model = CatBoostRegressor(
                    loss_function="MAE",
                    leaf_estimation_method="Exact",
                    iterations=240,
                    learning_rate=0.085,
                    depth=7,
                    random_seed=seed,
                    l2_leaf_reg=4,
                    boosting_type="Plain",
                    border_count=96,
                    task_type="GPU",
                    devices="0",
                    gpu_ram_part=0.13,
                    thread_count=4,
                    allow_writing_files=False,
                    verbose=False,
                    metric_period=40,
                )
                model.fit(Pool(x[:n], y[:n], thread_count=4))
                assert model.get_all_params()["task_type"] == "GPU"
                pred[col] = model.predict(Pool(x[n:], thread_count=4), task_type="GPU").clip(0, 1800)
                print(month, col, len(pred), metrics(pred.y, pred[col])["MAE"], flush=True)
        for method in methods:
            pred[method] = pred[[method + "_42", method + "_109"]].mean(axis=1)
        pred["month"] = month
        pred.to_parquet(out / f"details_{month}.parquet", compression="zstd")


def median(code, n, y, prev=None):
    k = gpu(code).astype("int64")
    nlevels = int(k[:n].max()) + 1
    counts = cp.bincount(k[:n], minlength=nlevels)
    ends = cp.cumsum(counts)
    scale = 6480001
    z = cp.sort(k[:n] * scale + gpu(y[:n]).astype("int64"))
    m = (
        z[(ends - 1 - counts // 2).clip(0)] % scale + z[(ends - 1 - (counts - 1) // 2).clip(0)] % scale
    ) / 7200
    key = k[n:]
    default = cp.median(gpu(y[:n])) / 3600 if prev is None else prev
    g = key.clip(0, nlevels - 1)
    return cp.where((key >= 0) & (key < nlevels) & (counts[g] >= 30), m[g], default)


def compare_details(src, out, ref):
    ref = pd.read_parquet(ref, columns=[]).index
    rows = []
    for m in ["2023-09", "2023-10"] + valid:
        cb = pd.read_parquet(out / f"details_{m}.parquet")
        o = pd.Timestamp(m + "-01", tz=zone)
        e = int((o + pd.DateOffset(months=1)).timestamp())
        hi = int(o.timestamp()) - 6480000
        lo = int((o - pd.Timedelta(hours=1800) - pd.DateOffset(months=3)).timestamp())
        a = pl.scan_parquet(src).filter(
            pl.col("good")
            & pl.col("ts").is_between(lo, e, closed="left")
            & ((pl.col("ts") < hi) | (pl.col("ts") >= int(o.timestamp())))
        )
        a = (
            a.select(
                "ts", "stop", "unique_key", "agency", "complaint_type", "descriptor", "descriptor_2"
            )
            .collect()
            .to_pandas()
        )
        n = a.ts.searchsorted(hi)
        assert np.array_equal(a.unique_key.iloc[n:].astype("int64"), cb.index)
        y = (a.stop - a.ts).to_numpy()
        assert a.stop.iloc[:n].max() < o.timestamp() and a.ts.iloc[n - 1] + 6480000 < o.timestamp()
        base = a.agency.fillna("∅") + "|" + a.complaint_type
        start = median(pd.factorize(base)[0], n, y)
        cb["median_topic"] = cp.asnumpy(start)
        for norm in [False, True]:
            k = base
            pred = start
            for field in ["descriptor", "descriptor_2"]:
                label = a[field].fillna("∅")
                if norm:
                    label = (
                        label.str.normalize("NFKC")
                        .str.strip()
                        .str.replace(r"\s+", " ", regex=True)
                        .str.upper()
                    )
                k = k + "|" + label
                pred = median(pd.factorize(k)[0], n, y, pred)
                if not norm and field == "descriptor":
                    cb["median_one"] = cp.asnumpy(pred)
            cb["median_casefold" if norm else "median_both"] = cp.asnumpy(pred)
        if m in valid:
            cb = cb[cb.index.isin(ref)]
        for label, t in [("all", cb), ("HPD", cb[cb.HPD]), ("HPD_case", cb[cb.variant])]:
            if not len(t):
                continue
            score = {"m": m, "group": label, "n": len(t)}
            for k in [
                "no_details",
                "one_detail",
                "both",
                "casefold",
                "median_topic",
                "median_one",
                "median_both",
                "median_casefold",
            ]:
                score[k] = float(cp.abs(gpu(t.y) - gpu(t[k])).mean())
            rows.append(score)
        print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(out / "granularity.csv", index=False)


def survey(f):
    cutoff = time0("2025-07") - 6480000
    q = pl.scan_parquet(f).filter(pl.col("ts") < cutoff)
    keys = [
        "unique_key",
        "agency",
        "complaint_type",
        "descriptor",
        "descriptor_2",
        "borough",
        "open_data_channel_type",
        "bbl",
        "latitude",
        "longitude",
        "ts",
        "stop",
        "good",
        "created_date",
        "closed_date",
    ]
    x = q.select(keys).collect()
    assert x["unique_key"].n_unique() == len(x) and x["ts"].is_sorted()
    t = pl.from_epoch("ts", time_unit="s").dt.replace_time_zone("UTC").dt.convert_time_zone(zone)
    u = pl.from_epoch("stop", time_unit="s").dt.replace_time_zone("UTC").dt.convert_time_zone(zone)
    s = pl.col("stop") - pl.col("ts")
    lot = pl.col("bbl").str.contains("^[1-5][0-9]{9}$").fill_null(False)
    food = (
        (pl.col("agency") == "DOHMH")
        & (pl.col("complaint_type") == "Food Poisoning")
        & (pl.col("created_date").str.slice(11, 8) == "00:00:00")
        & s.is_in([1, 2])
    )
    reason = (
        pl.when(pl.col("good"))
        .then(pl.lit("В целевой группе"))
        .when(pl.col("stop") < 0)
        .then(pl.lit("Нет доступного корректного времени закрытия"))
        .when(s < 0)
        .then(pl.lit("Отрицательный срок"))
        .when(s == 0)
        .then(pl.lit("Совпадают даты и время"))
        .when(food)
        .then(pl.lit("Food Poisoning, полночь, 1–2 с"))
        .when(s > 6480000)
        .then(pl.lit("Дольше 75 суток"))
        .otherwise(pl.lit("Иной статус или нет темы"))
    )
    x = x.with_columns(
        (s / 3600).alias("y"),
        t.dt.hour().alias("hour"),
        u.dt.hour().alias("endhour"),
        t.dt.strftime("%Y-%m").alias("month"),
        (t.dt.weekday() > 5).alias("weekend"),
        reason.alias("reason"),
    )

    def by(df, key):
        return (
            df.group_by(key)
            .agg(
                pl.len().alias("n"),
                pl.col("y").median().alias("median"),
                pl.col("y").quantile(0.9).alias("p90"),
                (pl.col("y") < 1).mean().alias("short"),
                (pl.col("y") > 720).mean().alias("tail"),
            )
            .sort("n", descending=True)
            .to_pandas()
        )

    groups = x.group_by("reason").len().sort("len", descending=True).to_pandas().set_index("reason")
    groups["%"] = groups.len / len(x) * 100
    missing = (
        x.select(
            [
                "complaint_type",
                "descriptor",
                "descriptor_2",
                "borough",
                "latitude",
                "bbl",
                "open_data_channel_type",
            ]
        )
        .null_count()
        .to_pandas()
        .T
    )
    missing.columns = ["n"]
    missing["%"] = missing.n / len(x) * 100
    good = x.filter(pl.col("good"))
    nlot = good.filter(lot).select(pl.col("bbl").n_unique()).item()
    n_independent = (
        good.filter(lot).select(pl.struct(["agency", "complaint_type", "ts", "bbl"]).n_unique()).item()
        + good.filter(~lot).height
    )
    y = gpu(good["y"].to_numpy())
    stats = dict(
        total=len(x),
        kept=len(good),
        independent=n_independent,
        buildings=nlot,
        topics=good["complaint_type"].n_unique(),
        agencies=good["agency"].n_unique(),
        mean=float(y.mean()),
        median=float(cp.median(y)),
        fast=float((y < 1).mean()),
        tail=float((y > 720).mean()),
        share=float(y[y > 720].sum() / y.sum()),
    )
    edges = cp.asarray([0, 1, 6, 24, 72, 168, 336, 720, 1080, 1800.001])
    bands = cp.asnumpy(cp.histogram(y, bins=edges)[0])
    topics = by(good, "complaint_type")
    jobs = good.filter(pl.col("agency").is_in(["NYPD", "HPD", "DOT", "DSNY"]))
    closure = (
        jobs.group_by("agency", "endhour")
        .len()
        .to_pandas()
        .pivot(index="endhour", columns="agency", values="len")
        .fillna(0)
    )
    # Registration-time traffic, including requests without usable targets.
    p = x.filter(pl.col("ts") >= time0("2023-12"))
    t0 = gpu(p["ts"].to_numpy())

    def prior(group, h):
        codes = gpu(pd.factorize(group)[0]).astype(cp.int64)
        z = codes * 100000000 + t0 - t0[0] + 3000000
        order = cp.sort(z)
        return cp.searchsorted(order, z, "left") - cp.searchsorted(order, z - 3600 * h, "left")

    lot_topic = p.select(
        pl.when(lot)
        .then(pl.concat_str("bbl", "complaint_type", separator="|"))
        .otherwise("unique_key")
        .alias("k")
    )["k"].to_pandas()
    rep = prior(lot_topic, 672)
    ag = p["agency"].to_pandas()
    last = prior(ag, 24)
    usual = (prior(ag, 672) - last) / 27
    load = (last + 1) / (usual + 1)
    sub = p.with_columns(
        pl.Series("prev", cp.asnumpy(rep)), pl.Series("pressure", cp.asnumpy(load))
    ).filter(pl.col("good") & (pl.col("ts") >= time0("2024-01")))
    hpd = sub.filter((pl.col("agency") == "HPD") & lot).with_columns(
        pl.col("prev").clip(0, 3).alias("prev"),
        pl.when(pl.col("pressure") < 0.8)
        .then(pl.lit("1 · <80%"))
        .when(pl.col("pressure") < 1.2)
        .then(pl.lit("2 · 80–120%"))
        .otherwise(pl.lit("3 · ≥120%"))
        .alias("load"),
    )
    return dict(
        stats=stats,
        quality=groups,
        missing=missing,
        bands=bands,
        topic=topics,
        agency=by(good, "agency"),
        month=by(good, "month").sort_values("month"),
        closure=closure / closure.sum(),
        repeat=by(hpd, "prev").sort_values("prev"),
        load=by(hpd, "load").sort_values("load"),
        hour=by(hpd, "hour").sort_values("hour"),
        weekend=by(hpd, "weekend"),
    )
