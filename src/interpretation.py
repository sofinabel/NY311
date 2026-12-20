"""Native TreeSHAP, exact grouped Shapley values in hours and local LIME surrogates."""

from pathlib import Path
import json
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor, Pool
from .ensemble import cols, original, predict
from lime.lime_base import LimeBase
from sklearn.linear_model import Ridge
from math import comb

sets = {
    "Ветвь A": ["A"],
    "Ветвь B": ["B", "direct", "cond", "short", "long"],
    "Прямая C": ["C"],
    "Риски": ["p7", "p30", "week", "cat7", "month", "p75"],
    "Кривая закрытия": ["survival"] + [k for k in cols if k.startswith("h")],
    "Специалисты": [
        "fast",
        "slow",
        "detail",
        "long_lgb",
        "long_cat",
        "long_q",
        "q0.1",
        "q0.3",
        "q0.7",
        "q0.9",
    ],
}


def dependent(d):
    d["delta"] = d.B - d.A
    d["relative"] = d.delta.abs() / (1 + d.A)
    d["dca"] = d.C - d.A
    d["dcb"] = d.C - d.B
    d["ds"] = d.survival - d.A
    d["dc"] = d.cond - d.direct
    d["dp"] = d.p7 - (d.week + d.cat7) / 2
    d["dl"] = d.p30 - d.month
    d["dt"] = d.long - (d.long_lgb + d.long_cat + d.long_q) / 3
    d["spread"] = d["q0.9"] - d.fast
    d["spread_long"] = d.slow - d["q0.1"]
    assert set(d.columns) == set(cols)
    return d


def explain(queries, background, models, control):
    # A missing group comes from the same donor as the other missing groups.
    g = len(sets)
    n = len(queries)
    b = len(background)
    ids = np.arange(2**g)
    masks = ((ids[:, None] >> np.arange(g)) & 1).astype(float)
    inputs = {}
    for i, group in enumerate(sets.values()):
        on = masks[:, i].astype(bool)[None, :, None]
        for k in group:
            inputs[k] = np.where(
                on, queries[k].to_numpy()[:, None, None], background[k].to_numpy()[None, None, :]
            ).ravel()
    x = dependent(pd.DataFrame(inputs))
    shap_w = np.zeros((len(ids), g))
    for j in range(g):
        for k in ids[masks[:, j] == 0]:
            weight = 1 / (g * comb(g - 1, int(masks[k].sum())))
            shap_w[k, j] -= weight
            shap_w[k + 2**j, j] += weight
    # Anchor is the full coalition, as required by LimeBase.
    local = masks[::-1]
    distance = np.linalg.norm(1 - local, axis=1)
    lime = LimeBase(lambda d: np.exp(-d * d / 1.25**2), random_state=42)
    tables = []
    diagnostics = []
    for name, pred in [
        ("Ансамбль", lambda inp: predict(models, inp)),
        ("Две ветви", lambda inp: original(control, inp)),
    ]:
        response = pred(x).reshape(n, len(ids), b).mean(axis=-1)
        full = pred(queries)
        phi = response @ shap_w
        assert np.allclose(full, response[:, -1], atol=1.0e-6, rtol=0)
        assert np.allclose(full, response[:, 0] + phi.sum(axis=1), atol=1.0e-6, rtol=0)
        for i, key in enumerate(queries.index):
            base, exp, score, est = lime.explain_instance_with_data(
                local,
                response[i, ::-1, None],
                distance,
                0,
                g,
                feature_selection="none",
                model_regressor=Ridge(alpha=0.01),
            )
            diagnostics.append([name, key, response[i, 0], full[i], score, float(est[0])])
            for j, label in enumerate(sets):
                tables.append([name, key, label, phi[i, j], dict(exp)[j]])
    return (
        pd.DataFrame(tables, columns=["Модель", "ID", "Блок", "SHAP", "LIME"]),
        pd.DataFrame(diagnostics, columns=["Модель", "ID", "Фон", "Прогноз", "R² LIME", "Оценка LIME"]),
    )


def fit_direct_explainer(dest):
    """Refit one MAE expert and save a fixed sample for TreeSHAP."""
    from .models import dataset, extend, make

    data = dataset()
    u, v, y, age, ix, ti, vi = make(*data, "2025-09", 12)
    u, v = extend(u, v, ti, vi, "d365")
    names = json.loads(Path("columns.json").read_text())["names"] + [
        "n365",
        "med365",
        "mean365",
        "p7_365",
        "p30_365",
    ]
    tr = Pool(u, y, thread_count=4, feature_names=names)
    model = CatBoostRegressor(
        loss_function="MAE",
        leaf_estimation_method="Exact",
        task_type="GPU",
        devices="0",
        iterations=400,
        learning_rate=0.085,
        depth=7,
        random_seed=42,
        l2_leaf_reg=4,
        boosting_type="Plain",
        border_count=96,
        gpu_ram_part=0.20,
        thread_count=4,
        allow_writing_files=False,
        verbose=False,
        metric_period=40,
    )
    model.fit(tr)
    assert model.get_all_params()["task_type"] == "GPU"
    pick = np.random.default_rng(42).choice(len(ix), size=1024, replace=False)
    sample = pd.DataFrame(v[pick], index=ix[pick], columns=names)
    dest = Path(dest)
    dest.mkdir(exist_ok=True, parents=True)
    model.save_model(str(dest / "direct.cbm"))
    sample.to_parquet(dest / "direct_inputs.parquet")
    print(len(names), len(sample), flush=True)


def record_tree(month, tag, model, values, index, names):
    """Native TreeSHAP for held-out rows. Always retain raw output units."""
    import os

    if month != "2025-09" or not os.getenv("NYC_TREE_DIR"):
        return
    folder = Path(os.environ["NYC_TREE_DIR"])
    folder.mkdir(exist_ok=True, parents=True)
    ids = pd.read_parquet(folder / "sample.parquet").index
    rows = pd.Index(index).get_indexer(ids)
    pos = rows[rows >= 0]
    if not len(pos):
        raise ValueError(f"No September examples for {tag}")
    if isinstance(values, Pool):
        pool = values.slice(pos.tolist())
    elif hasattr(model, "get_feature_importance"):
        pool = Pool(values[pos], thread_count=4)
    else:
        pool = None
    if pool is not None:
        # A previous GPU predict may leave the GPU evaluator active. TreeSHAP needs
        # CatBoost's native host evaluator on a detached copy of the fitted trees.
        model = model.copy()
        contributions = model.get_feature_importance(pool, type="ShapValues", thread_count=6)
        raw = model.predict(pool, prediction_type="RawFormulaVal", thread_count=4)
    else:
        batch = values[pos]
        contributions = model.predict(batch, pred_contrib=True, num_threads=6)
        raw = model.predict(batch, raw_score=True, num_threads=6)
    np.testing.assert_allclose(contributions.sum(axis=1), raw, atol=1e-5, rtol=1e-7)
    frame = pd.DataFrame(contributions[:, :-1], index=ids[rows >= 0], columns=names)
    assert frame.columns.is_unique
    frame.index.name = "id"
    frame.insert(0, "_raw", raw)
    frame.insert(0, "_base", contributions[:, -1])
    path = folder / f"{tag}.parquet"
    frame.to_parquet(path.with_suffix(".partial"), compression="zstd")
    path.with_suffix(".partial").replace(path)


def tree_sample(reference):
    # Same 1024 IDs as the independent direct model, plus a prespecified local example.
    pick = np.random.default_rng(42).choice(
        len(reference), size=min(1024, len(reference)), replace=False
    )
    key = reference.index[reference.complaint_type.eq("PLUMBING")][0]
    return reference.iloc[pick].index.union(pd.Index([key]), sort=False).rename("id")


def prepare_tree_sample(folder, reference):
    folder.mkdir(exist_ok=True, parents=True)
    pd.DataFrame(index=tree_sample(reference)).to_parquet(folder / "sample.parquet")


def position_shap(models, matrix):
    """Native TreeSHAP for each fitted meta-regressor, before clipping and rescaling."""
    from .ensemble import seeds, inp

    pool = inp(matrix)
    values = {}
    for seed, fitted in zip(seeds, models, strict=True):
        model = fitted.copy()
        contrib = model.get_feature_importance(pool, type="ShapValues", thread_count=6)
        raw = model.predict(pool, prediction_type="RawFormulaVal", thread_count=4)
        np.testing.assert_allclose(contrib.sum(1), raw, atol=1e-6, rtol=0)
        values[seed] = pd.DataFrame(contrib, index=matrix.index, columns=cols + ["_base"])
    all_values = pd.concat(values, names=["seed"])
    r = pd.concat([x.sum(axis=1) for x in values.values()], axis=1).clip(0, 1).mean(axis=1)
    lo = matrix[["A", "B", "C"]].min(axis=1)
    hi = matrix[["A", "B", "C"]].max(axis=1)
    np.testing.assert_allclose(lo + (hi - lo) * r, predict(models, matrix), atol=1e-5, rtol=1e-6)
    return all_values


def branch_shap(models, queries, background, batch_size=160):
    """Exact grouped Shapley values in hours over the 8 subsets of A, B and C.

    All raw outputs of a branch travel together. Recompute all 11 differences
    from scratch, including the deltas used to select the final point.
    """
    from .ensemble import h_grid

    groups = {
        "A": [
            "A",
            "week",
            "cat7",
            "month",
            "p75",
            "survival",
            *sets["Специалисты"],
            *[f"h{k}" for k in h_grid],
        ],
        "B": ["B", "direct", "cond", "short", "long", "p7", "p30"],
        "C": ["C"],
    }
    names = sum(groups.values(), [])
    assert len(set(names)) == len(names) == 40
    donors = background[cols]
    base = predict(models, donors).mean()
    blocks = []
    for offset in range(0, len(queries), batch_size):
        q = queries.iloc[offset : offset + batch_size][cols]
        n, b = len(q), len(donors)
        # Index j encodes the subset in three bits. Each pair uses one common donor.
        masks = np.arange(8)[:, None, None]
        combinations = {}
        for i, features in enumerate(groups.values()):
            for name in features:
                combinations[name] = np.where(
                    (masks & (1 << i)) != 0,
                    q[name].to_numpy()[None, :, None],
                    donors[name].to_numpy()[None, None, :],
                ).ravel()
        mixed = dependent(pd.DataFrame(combinations))
        v = predict(models, mixed[cols]).reshape(8, n, b).mean(axis=2)
        phi = np.zeros((n, 3))
        for i in range(3):
            bit = 1 << i
            for j in range(8):
                if not j & bit:
                    phi[:, i] += (v[j | bit] - v[j]) / (3 * comb(2, j.bit_count()))
        result = pd.DataFrame(phi, index=q.index, columns=list(groups))
        actual = predict(models, q)
        np.testing.assert_allclose(v[0], base, atol=1e-6, rtol=0)
        np.testing.assert_allclose(v[7], actual, atol=1e-6, rtol=0)
        np.testing.assert_allclose(base + phi.sum(1), actual, atol=1e-6, rtol=0)
        result["base"] = base
        result["forecast"] = actual
        blocks.append(result)
    return pd.concat(blocks, verify_integrity=True)


def _refit_trees(dev, reference, output):
    """One isolated September audit for older caches without per-tree explanations."""
    from .models import _step, _gpu_environment
    import tempfile

    with tempfile.TemporaryDirectory(prefix="nyc311-shap-") as path:
        root = Path(path)
        # Registration features for A only need the 2025 matrix. Keep the
        # original stream for the pre-2024 routing table and prior events.
        for stage in ["A", "BC", "HPD"]:
            work = root / stage
            (work / "checks").mkdir(parents=True)
            reference[["complaint_type"]].to_parquet(work / "checks/2025-09.parquet")
            raw = work / "raw.parquet"
            raw.symlink_to(dev.resolve())
            if stage == "BC":
                # Older rows also determine topic eligibility in the validation period.
                for job in ("buildings", "history", "temporal"):
                    _step(work, job, LAST_DAY="2025-09-30")
            else:
                if stage == "A":
                    _step(work, "year", 2025)
                    _step(work, "tree_registration", NYEARS=1)
                else:
                    for job in ("housing_source", "housing_features", "issues", "pairs", "events"):
                        _step(work, job, LAST_MONTH="2025-09-01")
            settings = _gpu_environment(work, work / "out", ["2025-09"], False)
            _step(work, "tree_audit", stage, NYC_TREE_DIR=output, **settings)


def branch_trees(root, report, reference):
    """Load a single optional cache, capture on rebuild or recreate from registrations."""
    from .models import groups, MOD
    from .ensemble import seeds
    from tempfile import TemporaryDirectory

    expected = (
        ["A." + k for block in groups.values() for k in block]
        + ["B." + k for k in MOD]
        + ["C.42", "C.109"]
        + [f"HPD.{variant}{seed}" for variant in ["control", "stable"] for seed in seeds]
    )
    cache = report / "shap_september.parquet"
    live = root / "work/development/tree_shap"
    ids = tree_sample(reference)

    def complete(folder):
        return all((folder / (k + ".parquet")).is_file() for k in expected) and pd.read_parquet(
            folder / "sample.parquet"
        ).index.equals(ids)

    def pack(folder, origin):
        data = pd.concat(
            {k: pd.read_parquet(folder / (k + ".parquet")) for k in expected}, names=["model", "id"]
        )
        data.attrs["origin"] = origin
        tmp = cache.with_suffix(".partial")
        data.to_parquet(tmp, compression="zstd")
        tmp.replace(cache)
        return data

    if report == root / "work/new_report" and complete(live):
        data = pack(live, "Объяснения обученных моделей текущего запуска")
    elif cache.exists():
        data = pd.read_parquet(cache)
    else:
        with TemporaryDirectory(prefix="nyc311-tree-scores-") as path:
            _refit_trees(root / "data/development.parquet", reference, Path(path))
            data = pack(
                Path(path), "Отдельное обучение компонентов за сентябрь с исходными параметрами"
            )
    if set(data.index.get_level_values(0)) != set(expected) or not data.loc["A.week"].index.equals(ids):
        raise ValueError(
            f"Кэш SHAP не соответствует сентябрьской выборке. Переместите {cache} и повторите расчёт."
        )
    assert data.index.is_unique and data.index.get_level_values(1).isin(ids).all()
    np.testing.assert_allclose(
        data._base + data.drop(columns=["_raw", "_base"]).sum(axis=1), data._raw, atol=1e-5, rtol=1e-7
    )
    print(data.attrs.get("origin", "TreeSHAP"), "· моделей", len(expected))
    return data


def tree_summary(data, ids):
    """Per-model means, keeping log-odds and hours separate. Ignore unavailable feature columns."""
    from .ensemble import h_grid

    binary = {"A.week", "A.cat7", "A.month", "A.p75", "B.p7", "B.p30"} | {f"A.h{h}" for h in h_grid}
    rows = []
    for tag, group in data.groupby(level="model", sort=False):
        frame = group.droplevel(0)
        frame = frame.loc[frame.index.isin(ids)].dropna(axis=1, how="all")
        phi = frame.drop(columns=["_raw", "_base"])
        order = phi.abs().mean().nlargest(3)
        rows.append(
            [
                tag,
                len(frame),
                "логит" if tag in binary else "ч",
                frame._base.mean(),
                *sum([[k, value] for k, value in order.items()], []),
            ]
        )
    return pd.DataFrame(
        rows,
        columns=[
            "Модель",
            "n",
            "Шкала",
            "Фон",
            "Признак 1",
            "|φ₁|",
            "Признак 2",
            "|φ₂|",
            "Признак 3",
            "|φ₃|",
        ],
    ).set_index("Модель")
