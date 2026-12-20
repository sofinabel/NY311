"""First-level risk, quantile and duration models. Each job runs on one GPU."""

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
import polars as pl
import cupy as cp
import lightgbm as lgb
from catboost import CatBoostRegressor, CatBoostClassifier, Pool
from .data import PROJECT, prepare_quarter
from .interpretation import record_tree, prepare_tree_sample
from .ensemble import zone as ZONE, CAP, gpu, h_grid, h_duration, predict_split, cols as meta_columns

# Fixed on the early folds. Never chosen using November labels.
PARAMETERS = {
    "h1080": {
        "n_estimators": 120,
        "max_depth": 12,
        "num_leaves": 60,
        "min_child_samples": 20,
        "learning_rate": 0.043706502115097697,
        "reg_lambda": 4.1968597070143625,
        "reg_alpha": 0.04438297546349824,
        "subsample": 0.7108355961605367,
        "colsample_bytree": 0.8946383024012565,
    },
    "h1800": {
        "n_estimators": 100,
        "max_depth": 5,
        "num_leaves": 12,
        "min_child_samples": 240,
        "learning_rate": 0.06583555797265858,
        "reg_lambda": 6.920306248341029,
        "reg_alpha": 1.458636362540101,
        "subsample": 0.957650607862332,
        "colsample_bytree": 0.6349308244160976,
    },
    "week": {
        "n_estimators": 320,
        "max_depth": 9,
        "num_leaves": 64,
        "min_child_samples": 90,
        "learning_rate": 0.051190503308640514,
        "reg_lambda": 0.06550960016042887,
        "reg_alpha": 0.0007562237485441671,
        "subsample": 0.8110948333000322,
        "colsample_bytree": 0.8631944439575118,
    },
    "long_lgb": {
        "n_estimators": 260,
        "max_depth": 5,
        "num_leaves": 16,
        "min_child_samples": 40,
        "learning_rate": 0.17893205787277333,
        "reg_lambda": 16.592429949781636,
        "reg_alpha": 4.871216705193743,
        "subsample": 0.9381057708871315,
        "colsample_bytree": 0.9980187290074467,
    },
    "long_cat": {
        "iterations": 100,
        "depth": 6,
        "learning_rate": 0.11315053195665897,
        "l2_leaf_reg": 0.18264325505854562,
        "random_strength": 0.4961850323788613,
        "bagging_temperature": 1.1781344391963677,
    },
    "slow": {
        "n_estimators": 280,
        "max_depth": 6,
        "num_leaves": 12,
        "min_child_samples": 120,
        "learning_rate": 0.08912615503093944,
        "reg_lambda": 7.725630091003005,
        "reg_alpha": 0.0006352205591687046,
        "subsample": 0.6414283933922451,
        "colsample_bytree": 0.9401085110154201,
    },
    "fast": {
        "n_estimators": 380,
        "max_depth": 10,
        "num_leaves": 84,
        "min_child_samples": 30,
        "learning_rate": 0.11134134539840165,
        "reg_lambda": 10.633673839988225,
        "reg_alpha": 0.7695960834884766,
        "subsample": 0.791360698619716,
        "colsample_bytree": 0.6959142247457002,
    },
    "q0.3": {
        "n_estimators": 320,
        "max_depth": 12,
        "num_leaves": 36,
        "min_child_samples": 240,
        "learning_rate": 0.038080483802301925,
        "reg_lambda": 16.283341872375043,
        "reg_alpha": 0.6433070298039588,
        "subsample": 0.9578853280699762,
        "colsample_bytree": 0.7445671991749214,
    },
    "q0.7": {
        "n_estimators": 220,
        "max_depth": 10,
        "num_leaves": 84,
        "min_child_samples": 180,
        "learning_rate": 0.16581892035762189,
        "reg_lambda": 0.22718417622430695,
        "reg_alpha": 0.0009541470148306634,
        "subsample": 0.9773689173025482,
        "colsample_bytree": 0.922755269051175,
    },
    "blend": {"cutoff7": 0.47250000000000003, "cutoff30": 0.9825, "weight": 0.44},
    "month": {
        "n_estimators": 100,
        "learning_rate": 0.08879283150062293,
        "num_leaves": 31,
        "min_child_samples": 230,
        "reg_lambda": 0.20589078094996519,
    },
    "h1440": {
        "n_estimators": 60,
        "learning_rate": 0.05399320861893772,
        "num_leaves": 15,
        "min_child_samples": 210,
        "reg_lambda": 0.27592975444882506,
    },
}
# The frozen quarter uses a single training cutoff for all three forecast months.


def forecast_months(m):
    if os.environ.get("FROZEN_QUARTER") == "yes":
        assert m == "2026-07"
        return 3
    return 1


def historical_cycle_medians(stream, fit_cutoff, verbose=True):
    # Границы окна фиксируем перед прогнозным месяцем.
    recent = stream.loc[
        stream.end.between(fit_cutoff - pd.Timedelta(days=14), fit_cutoff, inclusive="left")
    ].copy()
    recent["duration_h"] = (recent.end - recent.start).dt.total_seconds() / 3600
    recent["days_bin"] = (recent.duration_h / 24).round()
    topics = recent.groupby("complaint_type", observed=True)
    stats = topics.duration_h.agg(n="size", typical="median")
    stats["share"] = topics.days_bin.value_counts().groupby(level=0, observed=True).max() / stats.n
    selected = stats.loc[stats.n.ge(30) & stats.typical.ge(720) & stats.share.ge(0.80)]
    if verbose:
        print(selected.round(3).to_string())
    return selected.typical


def cycle_estimate(z, idx):
    # Дневные медианы сглаживают массовые выгрузки. У каждого дня один голос.
    subset = z.loc[idx]
    begin = subset.start.min().normalize() - pd.DateOffset(days=14)
    days = pd.date_range(begin, subset.start.max().normalize(), freq="D")
    observed = z[z.end.ge(begin) & z.end.lt(days[-1])]
    grouped = observed.groupby([observed.end.dt.normalize(), "complaint_type"], observed=True).hours
    daily = grouped.median().unstack().reindex(days).shift(1)
    count = grouped.size().unstack().reindex_like(daily).shift(1).fillna(0)
    n = count.rolling(14).sum()
    active = daily.rolling(14, min_periods=1).count()
    center = daily.rolling(14, min_periods=1).median()
    bins = (daily / 24).round()
    votes = np.maximum.reduce(
        [bins.eq(k).rolling(14).sum().to_numpy() for k in (7, 14, 30, 45, 60, 90)]
    )
    keep = (n >= 30) & (votes >= 7) & (votes > active / 2) & center.le(CAP)
    lookup = center.where(keep).stack()
    return lookup.reindex(
        pd.MultiIndex.from_arrays([subset.start.dt.normalize(), subset.complaint_type])
    ).set_axis(idx)


CAL = ["2024-04", "2024-05", "2024-06"]
EVAL = pd.date_range("2024-10-01", "2025-09-01", freq="MS").strftime("%Y-%m").tolist()

MOD = ["direct42", "direct109", "p7", "short", "long", "p30"]


def save(tab, p):
    tmp = p.with_suffix(".tmp")
    tab.to_parquet(tmp, compression="zstd")
    tmp.replace(p)


def build_checks():
    p = Path("checks")
    p.mkdir(exist_ok=True)
    df = pl.read_parquet("aids.parquet")
    cutoff = int(pd.Timestamp("2024-03-01", tz=ZONE).timestamp())
    raw = df.filter((pl.col("ts") >= cutoff) | (pl.col("stop") >= cutoff)).to_pandas()
    raw["start"] = pd.to_datetime(raw.ts, unit="s", utc=True).dt.tz_convert(ZONE)
    raw["end"] = pd.to_datetime(raw.stop.where(raw.stop >= raw.ts), unit="s", utc=True).dt.tz_convert(
        ZONE
    )
    raw["hours"] = (raw.stop - raw.ts) / 3600
    raw["complaint_type"] = raw.complaint_type.fillna("Не указано").astype("category")
    raw = raw.set_index("unique_key")
    # Independent reproduction of the topic-median benchmark and its registration IDs.
    pop = pl.read_parquet("ids.parquet")
    topic = cp.asarray(pop["topic"].to_numpy())
    reg = cp.asarray(pop["reg"].to_numpy())
    limit = 6480000
    dur = cp.asarray((pop["stop"] - pop["ts"]).to_numpy())
    ts = pop["ts"].to_numpy()
    nt = int(topic.max()) + 1
    for m in os.environ["FOLDS"].split(","):
        o = pd.Timestamp(m + "-01", tz=ZONE)
        r = o + pd.DateOffset(months=forecast_months(m))
        hi = o - pd.Timedelta(hours=1800)
        recent = raw.loc[
            (raw.start.ge(o) & raw.start.lt(r))
            | (raw.end.ge(o - pd.Timedelta(days=16)) & raw.end.lt(r))
        ]
        v = recent.loc[recent.start.between(o, r, inclusive="left")]
        med = historical_cycle_medians(recent, o, False)
        fixed = v.complaint_type.astype("string").map(med).astype(float)
        fixed = cycle_estimate(recent, v.index).fillna(fixed).clip(0, 1800)
        cv = v[["ts", "complaint_type", "present"]].assign(fixed=fixed)
        save(cv, p / (m + "_all.parquet"))
        b, c, d = ts.searchsorted([int(hi.timestamp()), int(o.timestamp()), int(r.timestamp())])
        ok = cp.bincount(topic[:b][reg[:b]], minlength=nt) >= 100
        ix = cp.flatnonzero(ok[topic[c:d]]) + c
        ids = pop["unique_key"].to_numpy()[cp.asnumpy(ix)]
        y = dur[ix] / 3600
        z = v.loc[ids, ["ts", "complaint_type"]].copy()
        assert v.loc[ids, "good"].all() and int(ts[b - 1]) + limit < o.timestamp()
        if m != "2026-11" and forecast_months(m) == 1:
            z["y"] = cp.asnumpy(y)
            z["stop"] = v.loc[ids, "stop"]
            assert np.allclose(z.y, (z.stop - z.ts) / 3600) and z.y.between(0, 1800).all()
        tk = cp.flatnonzero(ok[topic[:b]])
        size = cp.bincount(topic[tk], minlength=nt)
        ordered = cp.sort(topic[tk].astype("int64") * (limit + 1) + dur[tk])
        ends = cp.cumsum(size)
        md = (
            (ordered[(ends - 1 - size // 2).clip(0)] % (limit + 1))
            + (ordered[(ends - 1 - (size - 1) // 2).clip(0)] % (limit + 1))
        ) / 7200
        z["baseline"] = cp.asnumpy(md[topic[ix]])
        save(z, p / (m + ".parquet"))
        print(m, len(v), len(z), flush=True)


def make(ts, stop, reg, topic, ids, X, cat, m, s):
    o = pd.Timestamp(m + "-01", tz="America/New_York")
    hi = o - pd.Timedelta(hours=1800)
    lo = hi - pd.DateOffset(months=s) if s else pd.Timestamp("2020-01-01", tz="America/New_York")
    end = int(hi.timestamp())
    a, b, c, d = np.searchsorted(
        ts,
        [
            int(lo.timestamp()),
            end,
            int(o.timestamp()),
            int((o + pd.DateOffset(months=forecast_months(m))).timestamp()),
        ],
    )
    T = cp.asarray(topic[:d])
    R = cp.asarray(reg[:b])

    def keep(left):
        return cp.bincount(T[left:b][R[left:b]], minlength=int(T.max()) + 1) >= 100

    ti = cp.asnumpy(cp.flatnonzero(keep(a)[T[a:b]]) + a)
    vi = cp.asnumpy(cp.flatnonzero(keep(0)[T[c:d]]) + c)
    assert (
        ts[ti].max() + 6480000 < o.timestamp()
        and stop[ti].max() < o.timestamp()
        and ts[vi].min() >= o.timestamp()
    )
    # Compress ordinal codes using training vocabulary only.
    A = np.empty((len(ti), X.shape[1]), dtype="float32", order="F")
    V = np.empty((len(vi), X.shape[1]), dtype="float32", order="F")
    for j in range(X.shape[1]):
        col = X[:, j]
        u = col[ti]
        v = col[vi]
        if j in cat:
            g = cp.asarray(u, dtype=cp.int32) + 1
            z = cp.asarray(v, dtype=cp.int32) + 1
            obs = cp.bincount(g, minlength=int(z.max()) + 1) > 0
            obs[0] = False
            vocab = cp.where(obs, cp.cumsum(obs) - 1, -1)
            u = cp.asnumpy(vocab[g])
            v = cp.asnumpy(vocab[z])
        A[:, j] = u
        V[:, j] = v
    y = ((stop[ti] - ts[ti]) / 3600).astype("float32")
    ix = pd.Index(ids[vi], name="unique_key")
    print(time.ctime(), m, s, "fit", A.shape, V.shape, flush=True)
    return A, V, y, (end - ts[ti]) / 86400.0, ix, ti, vi


def fit_rmse(data, m, s, h, p):
    a, v, y, age, ix = data
    tab = pd.read_parquet(p) if p.exists() else pd.DataFrame(index=ix)
    assert tab.index.equals(ix)
    if all(k in tab for k in MOD):
        return
    w = None
    if h:
        w = cp.exp2(-cp.asarray(age) / h)
        w = cp.asnumpy((w / w.mean()).astype(cp.float32))
    test = Pool(v, thread_count=6)
    for name in MOD:
        if name in tab:
            continue
        start = time.time()
        cls = name.startswith("p")
        seed = 42 if name == "direct42" else 109 if name == "direct109" else 311
        par = dict(
            task_type="GPU",
            devices=str(cp.cuda.runtime.getDevice()),
            iterations=400 if name.startswith("direct") else 360,
            learning_rate=0.085,
            depth=8 if seed == 109 else 7,
            random_seed=seed,
            l2_leaf_reg=4,
            boosting_type="Plain",
            border_count=96,
            gpu_ram_part=0.48,
            thread_count=6,
            allow_writing_files=False,
            verbose=False,
            metric_period=40,
        )
        if name in ["short", "long"]:
            rows = (y > 168) if name == "long" else (y <= 168)
            pool = Pool(
                np.asfortranarray(a[rows]), y[rows], weight=w[rows] if h else None, thread_count=6
            )
        else:
            label = (y > (168 if name == "p7" else 720)).astype(np.int32) if cls else y
            pool = Pool(a, label, weight=w, thread_count=6)
        model = (
            CatBoostClassifier(loss_function="Logloss", **par)
            if cls
            else CatBoostRegressor(loss_function="RMSE", **par)
        )
        model.fit(pool)
        assert model.get_all_params()["task_type"] == "GPU"
        pred = cp.asarray(
            model.predict(test, task_type="GPU", prediction_type="RawFormulaVal", thread_count=6)
        )
        record_tree(
            m, "B." + name, model, test, ix, json.loads(Path("columns.json").read_text())["names"]
        )
        if cls:
            z = 1 / (1 + cp.exp(-pred))
        else:
            z = pred.clip(168 if name == "long" else 0, 168 if name == "short" else 1800)
        assert bool(cp.isfinite(z).all())
        tab[name] = cp.asnumpy(z)
        save(tab, p)
        print(time.ctime(), m, s, h, name, round(time.time() - start, 2), flush=True)
        del pool, model


common = dict(
    learning_rate=0.08,
    min_child_samples=80,
    reg_lambda=1.0,
    random_state=42,
    device_type="gpu",
    gpu_device_id=0,
    gpu_platform_id=0,
    gpu_use_dp=True,
    max_bin=63,
    is_enable_sparse=False,
    num_threads=5,
    verbosity=-1,
    feature_pre_filter=False,
)
defaults = dict(
    long_q=dict(num_leaves=15, n_estimators=140, min_child_samples=80, learning_rate=0.05, alpha=0.5),
    detail=dict(num_leaves=31, n_estimators=260, min_child_samples=85, learning_rate=0.055),
)
groups = {
    "special": ["long_lgb", "long_q", "long_cat"],
    "week": ["week", "cat7"],
    "month": ["month"],
    "p75": ["p75"],
    "fast": ["fast", "q0.7", "q0.9"],
    "slow": ["slow", "q0.1", "q0.3"],
    "detail": ["detail"],
    **{f"h{k}": [f"h{k}"] for k in h_grid},
}


def lparams(k):
    if k in ["long_q", "detail"]:
        extra = defaults[k]
    elif k in PARAMETERS:
        extra = PARAMETERS[k]
    elif k.startswith("q"):
        extra = dict(num_leaves=63, n_estimators=300)
    else:
        extra = dict(num_leaves=31, n_estimators=120, min_child_samples=50)
    obj = "binary"
    if k in ["long_lgb", "fast", "slow", "detail"]:
        obj = "regression_l1"
    if k.startswith("q") or k == "long_q":
        obj = "quantile"
    pars = {**common, **extra, "objective": obj}
    if k.startswith("q"):
        pars["alpha"] = float(k[1:])
    if "subsample" in pars:
        pars["subsample_freq"] = 1
    return pars


def catfit(k, x, v, y, w, cats, month, index, names):
    def frame(t):
        f = pd.DataFrame(t)
        for col in cats:
            f[col] = f[col].astype("int32")
        return f

    args = dict(
        task_type="GPU",
        devices=str(common["gpu_device_id"]),
        gpu_ram_part=0.32,
        thread_count=4,
        boosting_type="Plain",
        random_seed=42,
        verbose=False,
        allow_writing_files=False,
        metric_period=40,
    )
    if k == "cat7":
        model = CatBoostClassifier(
            iterations=300, depth=7, learning_rate=0.08, loss_function="Logloss", **args
        )
    else:
        model = CatBoostRegressor(
            **args,
            **PARAMETERS[k],
            loss_function="MAE",
            leaf_estimation_method="Exact",
            bootstrap_type="Bayesian",
        )
    tr = Pool(frame(x), y, weight=w, cat_features=cats, thread_count=4)
    te = Pool(frame(v), cat_features=cats, thread_count=4)
    model.fit(tr)
    assert model.get_all_params()["task_type"] == "GPU"
    record_tree(month, "A." + k, model, te, index, names)
    return (
        model.predict_proba(te, thread_count=4)[:, 1]
        if k == "cat7"
        else model.predict(te, thread_count=4)
    )


class Fold:
    def __init__(self):
        f = pl.read_parquet("aids.parquet")
        self.ts, self.stop, self.ids, self.good = [
            f[k].to_numpy() for k in ["ts", "stop", "unique_key", "good"]
        ]
        # An isolated September refit builds AX for 2025 only. Preserve the full routing history.
        routes = f
        if self.ts[0] >= pd.Timestamp(CAL[0] + "-01", tz=ZONE).timestamp():
            routes = pl.read_parquet("raw.parquet", columns=["ts", "stop", "complaint_type", "agency"])
        r = routes.filter(
            (pl.col("stop") < int(pd.Timestamp(CAL[0] + "-01", tz=ZONE).timestamp()))
            & (pl.col("stop") >= pl.col("ts"))
        )
        top = (
            r.group_by("complaint_type", "agency")
            .len()
            .sort(["len", "agency"], descending=[True, False])
            .unique("complaint_type", keep="first", maintain_order=True)
        )
        self.other = (
            f["complaint_type"]
            .is_in(top.filter(~pl.col("agency").is_in(["NYPD", "HPD"]))["complaint_type"].implode())
            .fill_null(False)
            .to_numpy()
        )
        self.X = {}

    def load(self, name):
        if name not in self.X:
            self.X[name] = (
                np.load(name + ".npy", mmap_mode="r"),
                json.loads(Path(name + ".json").read_text()),
            )
        return self.X[name]

    def cohort(self, m, s, key):
        t = self.ts
        o = pd.Timestamp(m + "-01", tz=ZONE)
        u = int(o.timestamp())
        gap = (
            168
            if key == "week"
            else int(key[1:]) if key.startswith("h") else 720 if key == "month" else 1800
        )
        stop = o - pd.Timedelta(hours=gap)
        if key in ["fast", "slow"]:
            stop = o - pd.DateOffset(months=1)
        if key == "month":
            stop = min(stop, o - pd.DateOffset(months=1))
        left = stop - pd.DateOffset(months=s) if s else pd.Timestamp("2020-01-01", tz=ZONE)
        lo, hi, c, d = t.searchsorted(
            [
                int(left.timestamp()),
                int(stop.timestamp()),
                u,
                int((o + pd.DateOffset(months=forecast_months(m))).timestamp()),
            ]
        )
        known = (self.stop[lo:hi] >= t[lo:hi]) & (self.stop[lo:hi] < u)
        y = np.where(known, self.stop[lo:hi] - t[lo:hi], u - t[lo:hi])
        assert hi <= c and t[hi - 1] < stop.timestamp()
        valid = np.arange(c, d)
        if key in ["week", "month", "p75"]:
            assert y[~known].min() > gap * 3600 if (~known).any() else True
            ix = np.arange(lo, hi)
            y = y > gap * 3600
        elif key.startswith("h"):
            lower = ([0] + h_grid)[h_grid.index(gap)]
            sel = (y > lower * 3600) if lower else (y >= 0)
            ix = lo + np.flatnonzero(sel)
            y = y[sel] <= gap * 3600
        else:
            if key == "special":
                sel = known & self.good[lo:hi] & (y > 720 * 3600)
            if key == "detail":
                sel = known & self.good[lo:hi] & self.other[lo:hi]
                valid = valid[self.other[valid]]
            if key in ["fast", "slow"]:
                sel = known & ((y > 168 * 3600) == (key == "slow"))
            ix = lo + np.flatnonzero(sel)
            y = y[sel] / 3600
            assert self.stop[ix].max() < u
        return ix, valid, y.astype("float32"), c, d

    def getx(self, key, cat, ix, valid):
        X, cfg = self.load("DX" if key == "detail" else "AX")
        sel = []
        for j, k in enumerate(cfg["names"]):
            if k.startswith(("relative_", "share_open_")) and not (key == "week" and cat):
                continue
            if k.startswith("lot_") and key in ["special", "month"]:
                continue
            if key in ["fast", "slow"] and k in [
                "point_mature",
                "point_long",
                "prev_age_h",
                "prev_open",
            ]:
                continue
            sel.append(j)
        self.names = [cfg["names"][j] for j in sel]
        cats = [i for i, j in enumerate(sel) if j in cfg["cats"]]
        a = np.empty((len(ix), len(sel)), dtype=np.float32, order="F")
        v = np.empty((len(valid), len(sel)), dtype=np.float32, order="F")
        for i, j in enumerate(sel):
            col = X[:, j]
            aa = col[ix]
            vv = col[valid]
            if i in cats:
                z = cp.asarray(aa, dtype=cp.int32)
                w = cp.asarray(vv, dtype=cp.int32)
                cnt = cp.bincount(z, minlength=int(w.max()) + 1)
                keep = cnt > 0
                if not cat:
                    cap = 225 if key == "detail" else 250
                    if int(keep.sum()) > cap:
                        keep[:] = False
                        keep[cp.argsort(-cnt)[:cap]] = True
                lookup = cp.where(keep, cp.cumsum(keep) - 1, -1)
                aa = cp.asnumpy(lookup[z])
                vv = cp.asnumpy(lookup[w])
            a[:, i] = aa
            v[:, i] = vv
        return a, v, cats

    def run(self, m, dest):
        s, h = 3, 0
        active = list(groups)
        print(time.ctime(), cp.cuda.runtime.getDeviceProperties(0)["name"], active)
        tab = pd.read_parquet(dest) if dest.exists() else None
        for key in active:
            todo = [k for k in groups[key] if (tab is None or k not in tab)]
            if not todo:
                continue
            then = time.time()
            ix, va, y, c, d = self.cohort(m, s, key)
            idx = pd.Index(self.ids[c:d], name="unique_key")
            if tab is None:
                tab = pd.DataFrame(index=idx)
            assert tab.index.equals(idx)
            w = None
            if h:
                w = cp.exp2((cp.asarray(self.ts[ix]) - self.ts[ix[-1]]) / (86400 * h))
                w = cp.asnumpy((w / w.mean()).astype("float32"))
            ds = None
            for k in todo:
                cat = k in ["cat7", "long_cat"]
                if ds is None or cat:
                    a, v, cats = self.getx(key, cat, ix, va)
                if cat:
                    out = catfit(k, a, v, y, w, cats, m, self.ids[va], self.names)
                else:
                    pars = lparams(k)
                    n = pars.pop("n_estimators")
                    if ds is None:
                        ds = lgb.Dataset(
                            a, label=y, weight=w, categorical_feature=cats, params=common
                        ).construct()
                        del a
                    model = lgb.train(pars, ds, num_boost_round=n, keep_training_booster=True)
                    assert model.params["device_type"] == "gpu"
                    out = model.predict(v, num_threads=5)
                    record_tree(m, "A." + k, model, v, self.ids[va], self.names)
                    del model
                if key == "special":
                    out = out.clip(720, 1800)
                if key == "fast":
                    out = out.clip(0, 168)
                if key == "slow":
                    out = out.clip(min=168)
                if key == "detail":
                    out = out.clip(0, 1800)
                assert np.isfinite(out).all()
                if len(va) == d - c:
                    tab[k] = out
                else:
                    tab[k] = np.nan
                    tab.iloc[va - c, -1] = out
                save(tab, dest)
                print(time.ctime(), m, s, h, k, len(ix), round(time.time() - then, 2), flush=True)
                then = time.time()
                if cat:
                    del a
            del ds, v, y, w, ix, va
        print(dest, "DONE")


def fit_housing(dates):
    P = Path("H")
    P.mkdir(exist_ok=True)
    g = json.loads(Path("bundler_labels.json").read_text())
    core = sum([g[k] for k in ["base", "detail", "priority", "size", "joint", "history"]], [])
    x = pd.read_parquet("bundler_X.parquet", columns=core)
    b = pd.read_parquet("bundler_y.parquet")
    assert x.index.equals(b.index)
    groups = [pd.read_parquet(k + ".parquet") for k in ["issues", "pairs", "repeat", "recent"]]
    assert all(u.index.equals(x.index) for u in groups)
    x = pd.concat([x, *groups], axis=1)
    del groups
    assert x.columns.is_unique
    print("H", x.shape, time.ctime(), cp.cuda.runtime.getDeviceProperties(0)["name"])
    prev = None
    for m in dates:
        s, h = 3, 0
        dest = P / f"{m}_{s}_{h}.parquet"
        if dest.exists() and len(pd.read_parquet(dest).columns) == 6:
            continue
        if prev != (m, s):
            o = pd.Timestamp(m + "-01", tz="America/New_York")
            hi = o - pd.Timedelta(hours=1800)
            lo = (
                hi - pd.DateOffset(months=s) if s else pd.Timestamp("2020-01-01", tz="America/New_York")
            )
            train = b.start.between(lo, hi, inclusive="left") & b.hours.between(0, 1800)
            valid = b.start.between(o, o + pd.DateOffset(months=forecast_months(m)), inclusive="left")
            assert (
                b.start[train].max() + pd.Timedelta(hours=1800) < o
                and not b.bundle[train].isin(b.bundle[valid]).any()
            )
            a = x[train].copy()
            v = x[valid].copy()
            for k in a.select_dtypes(include=["string", "category", "object"]):
                codes, keys = pd.factorize(a[k], sort=True)
                a[k] = codes
                v[k] = keys.get_indexer(v[k])
            y = b.hours[train].to_numpy(dtype=np.float32)
            age = (hi - b.start[train]).dt.total_seconds().to_numpy() / 86400
            idx = pd.Index(v.index.astype("int64"), name="unique_key")
            a = np.asfortranarray(a.to_numpy(dtype=np.float32))
            v = np.asfortranarray(v.to_numpy(dtype=np.float32))
            prev = (m, s)
        pred = pd.read_parquet(dest) if dest.exists() else pd.DataFrame(index=idx)
        assert pred.index.equals(idx)
        w = None
        if h:
            w = cp.exp2(-cp.asarray(age) / h)
            w = cp.asnumpy((w / w.mean()).astype("float32"))
        for tag, n in [("control", len(g["base"])), ("stable", a.shape[1])]:
            tr = Pool(a[:, :n], y, weight=w, thread_count=3)
            te = Pool(v[:, :n], thread_count=3)
            for seed in [42, 109, 311]:
                col = tag + str(seed)
                if col in pred:
                    continue
                then = time.time()
                model = CatBoostRegressor(
                    task_type="GPU",
                    devices=str(cp.cuda.runtime.getDevice()),
                    gpu_ram_part=0.16,
                    loss_function="MAE",
                    iterations=240,
                    learning_rate=0.08,
                    depth=7,
                    l2_leaf_reg=4,
                    leaf_estimation_method="Exact",
                    border_count=96,
                    random_seed=seed,
                    thread_count=3,
                    boosting_type="Plain",
                    allow_writing_files=False,
                    verbose=False,
                    metric_period=40,
                )
                model.fit(tr)
                assert model.get_all_params()["task_type"] == "GPU"
                p = model.predict(te, task_type="GPU", thread_count=3)
                assert np.isfinite(p).all()
                record_tree(m, "HPD." + col, model, te, idx, x.columns[:n])
                pred[col] = p.clip(0, 1800)
                save(pred, dest)
                print(
                    time.strftime("%H:%M:%S"),
                    m,
                    s,
                    h,
                    len(y),
                    col,
                    round(time.time() - then, 2),
                    flush=True,
                )
            del tr, te
    print("H DONE")


alpha = 0.6512096622113153


def reference(m):
    return pd.read_parquet("checks/" + m + ".parquet")


def path(side, m, k):
    return Path("full") / side / k / (m + ".parquet")


def dataset():
    x = np.load("X.npy", mmap_mode="r")
    cat = json.loads(Path("columns.json").read_text())["cats"]
    df = pd.read_parquet("ids.parquet")
    return [df[k].to_numpy() for k in ["ts", "stop", "reg", "topic", "unique_key"]] + [x, cat]


def extend(a, v, ti, vi, cols):
    block = np.load(cols + ".npy", mmap_mode="r")

    def join(x, idx):
        out = np.empty((len(x), x.shape[1] + block.shape[1]), dtype=np.float32, order="F")
        out[:, : x.shape[1]] = x
        for j in range(block.shape[1]):
            out[:, x.shape[1] + j] = block[:, j][idx]
        assert np.isfinite(out[:, x.shape[1]]).all()
        return out

    return join(a, ti), join(v, vi)


def previous(a, cv):
    pars = PARAMETERS["blend"]
    p = ((a.cat7 + a.week) / 2 - a.p75) / (1 - a.p75).clip(lower=1e-8)
    tails = {k: a[f"q{k}"] for k in [0.1, 0.3, 0.7, 0.9]}
    shortlong = predict_split(168, (p.clip(0, 1), a.fast, a.slow, tails), pars["cutoff7"])
    surv = h_duration(a[[f"h{k}" for k in h_grid]])
    base = pars["weight"] * gpu(surv) + (1 - pars["weight"]) * gpu(shortlong)
    special = (a.long_lgb + a.long_q + a.long_cat) / 3
    fixed = cv.fixed.fillna(special.where(a.month >= pars["cutoff30"]))
    out = cp.where(cp.isnan(gpu(fixed)), base, gpu(fixed)).clip(0, 1800)
    # Rolling medians use only strictly earlier predictions inside this fold.
    ix = np.flatnonzero(fixed.isna() & a.detail.notna())
    tags = pd.factorize(cv.complaint_type)[0]
    pos = ix[tags[ix].argsort(kind="stable")]
    timeaxis = pd.to_datetime(
        cv.ts.to_numpy()[pos]
        + pd.factorize(tags[pos])[0].astype("int64")
        * (128 if os.environ.get("NORMALIZED") == "yes" else 65)
        * 86400,
        unit="s",
    )
    assert timeaxis.is_monotonic_increasing

    def past(vec):
        return (
            pd.Series(vec[pos], index=timeaxis)
            .rolling("14D", min_periods=20, closed="left")
            .median()
            .to_numpy()
        )

    detail = a.detail.to_numpy()
    replace = pos[(np.abs(past(cp.asnumpy(out)) - past(detail)) > 336) & cv.present.to_numpy()[pos]]
    out[cp.asarray(replace)] = gpu(detail[replace])
    return out


def assemble_a(m):
    s, h = 3, 0
    k = "m3_h0"
    dest = Path("merged") / ("a_" + m + "_" + k + ".parquet")

    a = pd.read_parquet(path("A", m, k))
    cv = pd.read_parquet("checks/" + m + "_all.parquet")
    assert cv.index.equals(a.index) and a.drop(columns="detail").notna().all().all()
    out = previous(a, cv)
    z = pd.read_parquet(Path("H") / f"{m}_{s}_{h}.parquet")
    assert z.shape[1] == 6
    idx = cp.asarray(a.index.get_indexer(z.index))
    assert int(idx.min()) >= 0
    out[idx] = cp.stack(
        [
            (out[idx] + gpu(z["stable" + seed]) - gpu(z["control" + seed])).clip(0, 1800)
            for seed in ["42", "109", "311"]
        ]
    ).mean(axis=0)
    ids = reference(m).index
    ii = cp.asarray(a.index.get_indexer(ids))
    assert int(ii.min()) >= 0
    f = pd.DataFrame({"prev": cp.asnumpy(out[ii])}, index=ids)
    assert f.prev.notna().all()
    save(f, dest)
    return f.prev


def collect(m):
    r = reference(m)
    a = pd.read_parquet("full/A/m3_h0/" + m + ".parquet")
    b = pd.read_parquet("full/B/m12_h0/" + m + ".parquet")
    assert r.index.equals(b.index) and a.index.is_unique and r.index.is_unique
    hazards = a[["h" + str(k) for k in h_grid]]
    fa = assemble_a(m)
    assert fa.index.equals(r.index)
    v = r.copy()

    v["A"] = fa
    direct = (gpu(b.direct42) + gpu(b.direct109)) / 2
    cond = gpu(b.short) * (1 - gpu(b.p7)) + gpu(b.long) * gpu(b.p7)
    v["B"] = cp.asnumpy(direct + alpha * (cond - direct))
    v["p7"] = b.p7
    v["p30"] = b.p30
    v["delta"] = v.B - v.A
    v["relative"] = v.delta.abs() / (1 + v.A)
    v["direct"] = cp.asnumpy(direct)
    v["cond"] = cp.asnumpy(cond)
    v["short"] = b.short
    v["long"] = b.long
    v["survival"] = h_duration(hazards).loc[r.index]
    v = pd.concat([v, a.loc[r.index].fillna({"detail": -1})], axis=1, verify_integrity=True)
    v["ds"] = v.survival - v.A
    v["dc"] = v.cond - v.direct
    v["dp"] = v.p7 - (v.week + v.cat7) / 2
    v["dl"] = v.p30 - v.month
    v["dt"] = v.long - (v.long_lgb + v.long_cat + v.long_q) / 3
    v["spread"] = v["q0.9"] - v.fast
    v["spread_long"] = v.slow - v["q0.1"]
    direct = []
    for seed in [42, 109]:
        c = pd.read_parquet("pred/" + m + "_" + str(seed) + ".parquet", columns=["m12_h0_d365"])
        assert c.index.equals(r.index)
        direct.append(c.m12_h0_d365)
    v["C"] = sum(direct) / 2
    v["dca"] = v.C - v.A
    v["dcb"] = v.C - v.B
    assert v.notna().all().all()
    cols = meta_columns
    keep = [k for k in ["ts", "stop", "y", "complaint_type", "baseline"] if k in v] + cols
    save(v[keep], Path(os.environ["OUTPUT"]) / (m + ".parquet"))
    print("collected", m, len(v), flush=True)


def worker(card=0, stages=("HPD", "A", "BC")):
    cp.cuda.Device(card).use()
    common["gpu_device_id"] = card
    print("Device", card, cp.cuda.runtime.getDeviceProperties(card)["name"], flush=True)
    dates = os.environ["FOLDS"].split(",")
    if os.getenv("NYC_TREE_DIR") and "2025-09" in dates:
        prepare_tree_sample(Path(os.environ["NYC_TREE_DIR"]), reference("2025-09"))
    for folder in ["pred", "merged", "locks", "full/A/m3_h0", "full/B/m12_h0"]:
        Path(folder).mkdir(exist_ok=True, parents=True)
    if "HPD" in stages:
        fit_housing(dates)
    if "A" in stages:
        f = Fold()
    if "BC" in stages:
        data = dataset()
    for m in dates:
        for stage in stages:
            if stage == "HPD":
                continue
            lock = Path("locks") / (stage + m + ".lock")
            done = lock.with_suffix(".done")
            if done.exists():
                continue
            try:
                lock.touch(exist_ok=False)
            except FileExistsError:
                raise RuntimeError(f"Check unfinished or active stage: {lock}")
            print(time.ctime(), stage, m, "BEGIN", flush=True)
            try:
                if stage == "A":
                    dest = path("A", m, "m3_h0")
                    f.run(m, dest)
                else:
                    u, v, y, age, ix, ti, vi = make(*data, m, 12)
                    fit_rmse((u, v, y, age, ix), m, 12, 0, path("B", m, "m12_h0"))
                    u, v = extend(u, v, ti, vi, "d365")
                    for seed in [42, 109]:
                        dest = Path("pred") / f"{m}_{seed}.parquet"
                        if dest.exists():
                            continue
                        model = CatBoostRegressor(
                            loss_function="MAE",
                            leaf_estimation_method="Exact",
                            task_type="GPU",
                            devices=str(card),
                            iterations=400,
                            learning_rate=0.085,
                            depth=7 if seed == 42 else 8,
                            random_seed=seed,
                            l2_leaf_reg=4,
                            boosting_type="Plain",
                            border_count=96,
                            gpu_ram_part=0.45,
                            thread_count=6,
                            allow_writing_files=False,
                            verbose=False,
                            metric_period=40,
                        )
                        model.fit(Pool(u, y, thread_count=6))
                        assert model.get_all_params()["task_type"] == "GPU"
                        z = cp.asarray(
                            model.predict(Pool(v, thread_count=6), task_type="GPU", thread_count=6)
                        ).clip(0, 1800)
                        names = json.loads(Path("columns.json").read_text())["names"] + [
                            "n365",
                            "med365",
                            "mean365",
                            "p7_365",
                            "p30_365",
                        ]
                        record_tree(m, "C." + str(seed), model, v, ix, names)
                        save(pd.DataFrame({"m12_h0_d365": cp.asnumpy(z)}, index=ix), dest)
                        print("C", m, seed, flush=True)
                    del u, v, y, age, ix, ti, vi
                done.touch()
                print(time.ctime(), stage, m, "DONE", flush=True)
            finally:
                lock.unlink(missing_ok=True)


# GPU training steps run in fresh Python processes. This releases the CuPy and
# boosting libraries' memory between stages without restarting the notebook.
def _step(folder, job, *args, **settings):
    env = dict(
        os.environ,
        OMP_NUM_THREADS="5",
        OPENBLAS_NUM_THREADS="2",
        POLARS_MAX_THREADS="8",
        PYTHONUTF8="1",
    )
    env["PYTHONPATH"] = os.pathsep.join([str(PROJECT), env.get("PYTHONPATH", "")])
    env.update({k: str(v) for k, v in settings.items()})
    log = folder / (job + ".log")
    print(job, *args, flush=True)
    with log.open("a", encoding="utf-8") as stream:
        result = subprocess.run(
            [sys.executable, "-u", "-m", "src.models", job, *map(str, args)],
            cwd=folder,
            env=env,
            stdout=stream,
            stderr=subprocess.STDOUT,
        )
    if result.returncode:
        with log.open("rb") as errors:
            errors.seek(max(0, log.stat().st_size - 2000))
            raise RuntimeError(f"{job} failed. See {log}\n" + errors.read().decode(errors="replace"))


def _gpu_environment(folder, output, dates, normalized, frozen=False):
    icd = folder / "icd"
    icd.mkdir(exist_ok=True, parents=True)
    (icd / "nvidia.icd").write_text("libnvidia-opencl.so.1\n")
    output.mkdir(exist_ok=True, parents=True)
    return dict(
        OCL_ICD_VENDORS=icd,
        OUTPUT=output,
        FOLDS=",".join(dates),
        NORMALIZED="yes" if normalized else "no",
        FROZEN_QUARTER="yes" if frozen else "no",
    )


def train_period(root, stage, output, normalized=False):
    """Build 12 chronological folds for development or the later application period."""
    if stage == "development":
        dates = EVAL
        last = "2025-09-30"
    elif stage == "extension":
        dates = list(pd.date_range("2025-10-01", "2026-08-01", freq="MS").strftime("%Y-%m")) + [
            "2026-11"
        ]
        last = "2026-11-30"
    else:
        raise ValueError(stage)
    root = Path(root).resolve()
    work = root / "work" / stage
    source = root / "work/normalized" if normalized else root / "data"
    settings = _gpu_environment(work, Path(output).resolve(), dates, normalized)
    year = int(last[:4])
    settings.update(LAST_DAY=last, LAST_MONTH=last[:7] + "-01", NYEARS=year - 2019)
    marker = work / "prepared.ok"
    if not marker.exists():
        _step(work, "raw", source, stage, **settings)
        for y in range(2020, year + 1):
            _step(work, "year", y, **settings)
        for job in (
            "registration",
            "buildings",
            "history",
            "temporal",
            "housing_source",
            "housing_features",
            "issues",
            "pairs",
            "events",
            "checks",
        ):
            _step(work, job, **settings)
        marker.touch()
    if stage == "development" and not normalized:
        settings["NYC_TREE_DIR"] = work / "tree_shap"
    _step(work, "train", **settings)
    _step(work, "collect", **settings)


def prepare_explainer(root, models):
    _step(root / "work/development", "explain", models)


def train_quarter(root):
    """Freeze model parameters in July. Use a single 3-month validation cohort."""
    folder = root / "work/quarter"
    source = root / "work/extension"
    settings = _gpu_environment(folder, folder / "features", ["2026-07"], True, True)
    inputs = (
        "AX.npy AX.json DX.npy DX.json X.npy d365.npy columns.json aids.parquet ids.parquet "
        "bundler_labels.json bundler_X.parquet bundler_y.parquet issues.parquet pairs.parquet "
        "repeat.parquet recent.parquet"
    )
    for name in inputs.split():
        link = folder / name
        if not link.is_symlink() and not link.exists():
            link.symlink_to(source / name)
    for job in ("checks", "train", "collect"):
        _step(folder, job, **settings)
    shutil.copyfile(folder / "features/2026-07.parquet", root / "features/quarter.parquet")


def train_normalized(root):
    """Retrospective run using canonical within-agency names, separate from the original test."""
    root = Path(root).resolve()
    fresh = root / "unified/work/fresh"
    for folder in ("data", "features", "report", "models"):
        (fresh / folder).mkdir(exist_ok=True, parents=True)
    target = fresh / "data/quarter.parquet"
    if not target.exists():
        shutil.copyfile(prepare_quarter(root), target)
    _step(fresh, "normalize", root)
    train_period(fresh, "development", fresh / "features", normalized=True)
    _step(fresh, "details")
    _step(fresh, "resolution", root / "work/new_report/validation.parquet")
    train_period(fresh, "extension", fresh / "features", normalized=True)
    train_quarter(fresh)
    for month in [*EVAL[-3:], "2026-07", "2026-08", "2026-11"]:
        _step(fresh, "meta", month)


def _execute(job, *args):
    from . import features, data, validation, ensemble

    here = Path.cwd()
    if job == "raw":
        data.raw_stream(Path(args[0]), args[1] == "extension")
    elif job == "year":
        features.build_year(int(args[0]))
    elif job == "registration":
        features.registration_matrix()
    elif job == "buildings":
        features.building_history()
    elif job == "history":
        features.history_matrix()
    elif job == "temporal":
        features.temporal_features()
    elif job == "housing_source":
        features.housing_source()
    elif job == "housing_features":
        features.housing_features()
    elif job in {"issues", "pairs", "events"}:
        features.housing_history(job)
    elif job == "checks":
        build_checks()
    elif job == "train":
        worker()
    elif job == "tree_registration":
        features.registration_matrix(first_year=2025)
    elif job == "tree_audit":
        worker(stages=[args[0]])
    elif job == "collect":
        for month in os.environ["FOLDS"].split(","):
            collect(month)
    elif job == "explain":
        from .interpretation import fit_direct_explainer

        fit_direct_explainer(Path(args[0]))
    elif job == "normalize":
        data.normalized_snapshots(Path(args[0]), here / "work/normalized")
    elif job == "details":
        validation.evaluate_details(here / "work/normalized/development.parquet", here / "report")
    elif job == "resolution":
        validation.compare_details(
            here / "work/normalized/development.parquet", here / "report", Path(args[0])
        )
    elif job == "meta":
        month = args[0]
        train = ensemble.training(here / "features", month)
        ensemble.fit(train, month, here / "models")
    else:
        raise ValueError(job)


if __name__ == "__main__":
    _execute(*sys.argv[1:])
