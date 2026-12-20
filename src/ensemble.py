"""Second-level train, inference and consistency checks. No target is accepted by prediction functions."""

from pathlib import Path
import numpy as np, pandas as pd, cupy as cp
from catboost import CatBoostRegressor, Pool

CAP = 1800
zone = "America/New_York"
seeds = (42, 109, 311)
valid = ["2025-07", "2025-08", "2025-09"]
test = "2026-11"
basic = ["p7", "p30", "A", "B", "delta", "relative"]
extra = "direct cond short long survival long_lgb long_q long_cat week cat7 month p75 fast q0.7 q0.9 slow q0.1 q0.3 detail h1 h3 h6 h12 h24 h48 h72 h120 h168 h240 h336 h504 h720 h1080 h1440 h1800 ds dc dp dl dt spread spread_long".split()
cols = basic + extra + ["C", "dca", "dcb"]
assert len(set(cols)) == 51 and not set(
    ["y", "stop", "ts", "status", "good", "baseline", "unique_key"]
).intersection(cols)


def gpu(v):
    return v if isinstance(v, cp.ndarray) else cp.asarray(np.asarray(v))


def time0(m):
    return int(pd.Timestamp(m + "-01", tz=zone).timestamp())


def bounds(x):
    z = gpu(x[["A", "B", "C"]])
    return z.min(axis=1), z.max(axis=1)


def inp(x):
    return Pool(x[cols].to_numpy(dtype=np.float32), feature_names=cols, thread_count=4)


def model_file(folder, m, seed):
    return Path(folder) / f"{m}_tail50_{seed}.cbm"


def load(folder, m):
    result = []
    for seed in seeds:
        model = CatBoostRegressor().load_model(str(model_file(folder, m, seed)))
        assert model.feature_names_ == cols
        assert model.get_all_params()["task_type"] == "GPU"
        result.append(model)
    return result


def predict(models, x):
    lo, hi = bounds(x)
    features = inp(x)
    weights = cp.stack(
        [
            cp.asarray(model.predict(features, task_type="GPU", thread_count=4)).clip(0, 1)
            for model in models
        ]
    )
    result = cp.mean((lo + weights * (hi - lo)).clip(0, 1800), axis=0)
    assert bool(cp.isfinite(result).all())
    return cp.asnumpy(result)


def fit_control(z, m):
    """Learn a convex weight between A and B on preceding out-of-fold predictions."""
    assert z.ts.max() + 6480000 < time0(m) and z.stop.max() < time0(m)
    delta = (z.B - z.A).to_numpy()
    np.testing.assert_allclose(delta, z.delta, atol=1e-4)
    ratio = np.divide((z.y - z.A).to_numpy(), delta, out=np.zeros(len(z)), where=delta != 0)
    pool = Pool(
        z[basic].to_numpy(dtype=np.float32), ratio.clip(0, 1), weight=np.abs(delta), thread_count=4
    )
    model = CatBoostRegressor(
        loss_function="MAE",
        iterations=150,
        depth=5,
        l2_leaf_reg=6,
        random_seed=42,
        boosting_type="Plain",
        leaf_estimation_method="Exact",
        gpu_ram_part=0.08,
        thread_count=3,
        task_type="GPU",
        devices="0",
        learning_rate=0.08,
        metric_period=50,
        verbose=False,
        allow_writing_files=False,
    )
    return model.fit(pool)


def original(model, x):
    mat = Pool(x[basic].to_numpy(dtype=np.float32), thread_count=4)
    w = cp.asarray(model.predict(mat, task_type="GPU", thread_count=4)).clip(0, 1)
    return cp.asnumpy(gpu(x.A) + w * gpu(x.delta))


def read_month(folder, m):
    keys = ["ts", "complaint_type", "baseline"] + cols + ([] if m == test else ["stop", "y"])
    x = pd.read_parquet(Path(folder) / (m + ".parquet"), columns=keys)
    assert x.index.is_unique and x.ts.is_monotonic_increasing
    assert (
        x.ts.min() >= time0(m)
        and x.ts.max() < (pd.Timestamp(m + "-01", tz=zone) + pd.DateOffset(months=1)).timestamp()
    )
    assert np.isfinite(x[cols].to_numpy()).all()
    return x


def training(folder, m):
    end = time0(m) - 6480000
    months = pd.date_range(
        "2024-10-01",
        pd.Timestamp(end, unit="s", tz="UTC").tz_convert(zone).strftime("%Y-%m-%d"),
        freq="MS",
    )
    files = [Path(folder) / (d.strftime("%Y-%m") + ".parquet") for d in months]
    z = pd.concat(
        [
            pd.read_parquet(f, columns=["ts", "stop", "y"] + cols, filters=[("ts", "<", end)])
            for f in files
        ],
        verify_integrity=True,
    )
    assert z.ts.is_monotonic_increasing and z.ts.max() < end and z.stop.max() < time0(m)
    assert np.allclose(z.y, (z.stop - z.ts) / 3600) and z.y.between(0, 1800).all()
    return z


def fit(z, m, folder, penalty=1.5):
    assert z.ts.max() + 6480000 < time0(m) and z.stop.max() < time0(m)
    Path(folder).mkdir(exist_ok=True, parents=True)
    lo, hi = bounds(z)
    span = hi - lo
    y = gpu(z.y)
    label = ((y - lo) / cp.where(span > 0, span, 1)).clip(0, 1)
    weights = span * cp.where(y > 720, penalty, 1.0)
    train = Pool(
        z[cols].to_numpy(dtype=np.float32),
        cp.asnumpy(label),
        weight=cp.asnumpy(weights),
        feature_names=cols,
        thread_count=4,
    )
    for seed in seeds:
        model = CatBoostRegressor(
            loss_function="MAE",
            leaf_estimation_method="Exact",
            iterations=150,
            boosting_type="Plain",
            depth=5,
            learning_rate=0.08,
            l2_leaf_reg=6,
            random_seed=seed,
            task_type="GPU",
            devices=str(cp.cuda.runtime.getDevice()),
            gpu_ram_part=0.20,
            allow_writing_files=False,
            verbose=False,
            thread_count=4,
            metric_period=50,
        )
        model.fit(train)
        assert model.get_all_params()["task_type"] == "GPU"
        model.save_model(str(model_file(folder, m, seed)))
    return load(folder, m)


def metrics(y, p):
    y = gpu(y).astype("float64")
    z = gpu(p).astype("float64")
    assert y.ndim == 1 and y.shape == z.shape and bool(cp.isfinite(y + z).all())
    d = z - y
    return dict(
        n=len(y),
        MAE=float(cp.abs(d).mean()),
        MedAE=float(cp.median(cp.abs(d))),
        RMSE=float(cp.sqrt(cp.mean(d * d))),
        sMAPE=float(cp.mean(200 * cp.abs(d) / cp.maximum(cp.abs(y) + cp.abs(z), 1e-12))),
        R2=float(1 - cp.mean(d * d) / cp.var(y)),
        bias=float(d.mean()),
    )


def evaluate(df, columns):
    return pd.DataFrame({k: metrics(df.y, df[k]) for k in columns}).T


def forecast(root, source, m, folder, train=False):
    if train:
        z = training(source, m)
        print(
            f"{m} · обучение второго уровня, {len(z):,} примеров. Последняя регистрация",
            pd.to_datetime(z.ts.max(), unit="s", utc=True).tz_convert(zone),
        )
        fit(z, m, folder, penalty=1.5)
        del z
    x = read_month(source, m)
    if m == test:
        assert not set(["y", "stop", "good", "closed_date", "status"]).intersection(x.columns)
    row = x[["ts", "complaint_type", "baseline"]].copy()
    row["model"] = predict(load(folder, m), x[cols])
    assert row.model.between(0, 1800).all()
    destination = root / ("work/new_report" if train else "report")
    destination.mkdir(exist_ok=True, parents=True)
    row.to_parquet(destination / f"prediction_{m}.parquet", compression="zstd")
    if m != test:
        row["y"] = x.y
    return row


def score_november(path, forecast, cut="2026-12-15"):
    labels = pd.read_parquet(path)
    labels["unique_key"] = labels.unique_key.astype("int64")
    labels = labels.set_index("unique_key", verify_integrity=True)
    assert labels.created_date.str[:7].eq("2026-11").all()
    assert not labels.empty and labels.created_date.str[:10].nunique() == 30
    d = forecast.join(labels.drop(columns=["complaint_type"]), rsuffix="_check", validate="one_to_one")
    assert d.ts.eq(d.ts_check).all() and d.index.is_unique
    d["day"] = d.created_date.str[:10]
    d["y"] = (d.stop - d.ts) / 3600
    boundary = int(pd.Timestamp(cut, tz=zone).timestamp())
    assert d.ts.max() + 336 * 3600 < boundary
    assert (d.stop < boundary).all()
    known = d.good
    unresolved = d.closed_date.isna()
    assert not (known & unresolved).any()
    assert d.loc[known, "y"].between(1 / 3600, 1800).all()
    unusable = ~known & ~unresolved
    counts = pd.Series(
        {
            "Выгрузка за ноябрь": len(labels),
            "Неоднозначное время регистрации": int((labels.ts < 0).sum()),
            "Без поддержки темы или с пустой темой": int((labels.ts > 0).sum() - len(d)),
            "Получили прогноз": len(d),
            "Есть пригодное закрытие": int(known.sum()),
            "Нет зарегистрированного закрытия к срезу": int(unresolved.sum()),
            "Другие исключения после прогноза": int(unusable.sum()),
        },
        name="Заявки",
    )
    assert int(known.sum() + unresolved.sum() + unusable.sum()) == len(d)
    capped = d.loc[known | unresolved].copy()
    capped["y"] = capped.y.where(capped.good, 336).clip(upper=336)
    for k in ["baseline", "model"]:
        capped[k] = capped[k].clip(upper=336)
    full = d.loc[known].copy()
    scores = pd.concat(
        {
            "Закрытые к срезу": evaluate(full, ["baseline", "model"]),
            "С ограничением 14 суток": evaluate(capped, ["baseline", "model"]),
        },
        names=["Оценка", "Прогноз"],
    )
    return counts, d, full, capped, scores


def grouped(d, k):
    t = d.assign(base_error=(d.baseline - d.y).abs(), err=(d.model - d.y).abs(), signed=d.model - d.y)
    g = t.groupby(k, observed=True).agg(
        n=("y", "size"),
        медиана=("y", "median"),
        baseline=("base_error", "mean"),
        MAE=("err", "mean"),
        смещение=("signed", "mean"),
    )
    g["выигрыш"] = g.baseline - g.MAE
    g["вклад"] = g.n * g.MAE / len(t)
    return g.sort_values("вклад", ascending=False)


def shift(x, y):
    p = x.value_counts(normalize=True)
    q = y.value_counts(normalize=True)
    s = pd.concat([p, q], axis=1, keys=["Было", "Стало"]).fillna(0)
    s["Δ, п.п."] = (s.Стало - s.Было) * 100
    return (
        float(s["Δ, п.п."].abs().sum() / 200),
        s.loc[s["Δ, п.п."].abs().sort_values(ascending=False).index],
    )


def quarter(source, models, data, train=False):
    m = "2026-07"
    if train:
        z = training(source, m)
        assert z.ts.max() + 1800 * 3600 < time0(m) and z.stop.max() < time0(m)
        print("Обучение весов до июля", len(z), pd.Timestamp(z.ts.max(), unit="s", tz=zone))
        fit(z, m, models)
        del z
    x = pd.read_parquet(source / "quarter.parquet")
    assert x.index.is_unique and x.ts.between(time0(m), time0("2026-10"), inclusive="left").all()
    assert not {"stop", "y", "good", "status"}.intersection(x)
    f = x[["ts", "complaint_type", "baseline"]].copy()
    f["model"] = predict(load(models, m), x[cols])
    labels = pd.read_parquet(data / "quarter.parquet").set_index("unique_key")
    assert labels.index.is_unique
    labels = labels.loc[f.index]
    assert f.ts.eq(labels.ts).all()
    assert (f.ts + 6480000 < pd.Timestamp("2026-12-15", tz=zone).timestamp()).all()
    f["y"] = (labels.stop - f.ts) / 3600
    assert f.y.between(1 / 3600, 1800).all()
    f["period"] = pd.to_datetime(f.ts, unit="s", utc=True).dt.tz_convert(zone).dt.strftime("%Y-%m")
    return f


def conditional_median(prob_long, short_median, long_median, tail, hours):
    # Интерполируем по монотонной сетке. Сортировка устраняет пересечения квантилей.
    def interpolate(level, grid, values):
        ordered = cp.sort(cp.column_stack([gpu(v) for v in values]), axis=1)
        j = cp.clip(cp.searchsorted(grid, level) - 1, 0, len(grid) - 2)
        weight = (level - grid[j]) / (grid[j + 1] - grid[j])
        rows = cp.arange(len(level))
        return (1 - weight) * ordered[rows, j] + weight * ordered[rows, j + 1]

    p = gpu(prob_long)
    boundary = cp.full(len(p), hours)
    upper = 0.5 / cp.maximum(1 - p, 0.5)
    lower = 1 - 0.5 / cp.maximum(p, 0.5)
    s = interpolate(
        upper, cp.array([0.5, 0.7, 0.9, 1.0]), [short_median, tail[0.7], tail[0.9], boundary]
    )
    l = interpolate(
        lower, cp.array([0.0, 0.1, 0.3, 0.5]), [boundary, tail[0.1], tail[0.3], long_median]
    )
    return pd.Series(cp.asnumpy(cp.where(p < 0.5, s, l)), index=prob_long.index)


def shift_probability(p, cutoff):
    # При p = cutoff преобразованная вероятность равна 0,5.
    return p * (1 - cutoff) / (p * (1 - cutoff) + (1 - p) * cutoff)


def predict_split(hours, pieces, cutoff=0.5):
    p, fast, slow, tails = pieces
    shifted = shift_probability(p, cutoff)
    return conditional_median(shifted, fast, slow, tails, hours=hours)


h_grid = [1, 3, 6, 12, 24, 48, 72, 120, 168, 240, 336, 504, 720, 1080, 1440, 1800]


def h_duration(hazards):
    # Условная медиана закрытия за 75 суток.
    survival = cp.cumprod(1 - gpu(hazards), axis=1)
    assert bool(((survival >= 0) & (survival <= 1)).all()) and bool(
        (cp.diff(survival, axis=1) <= 0).all()
    )
    grid = cp.array([0] + h_grid)
    curves = cp.column_stack([cp.ones(len(survival)), survival])
    curves = (curves - curves[:, -1:]) / cp.maximum(1 - curves[:, -1:], 1e-12)
    j = cp.clip((curves > 0.5).sum(axis=1), 1, len(grid) - 1)
    i = cp.arange(len(j))
    a, b = curves[i, j - 1], curves[i, j]
    weight = ((a - 0.5) / cp.maximum(a - b, 1e-12)).clip(0, 1)
    values = grid[j - 1] + weight * (grid[j] - grid[j - 1])
    return pd.Series(cp.asnumpy(values), index=hazards.index)
