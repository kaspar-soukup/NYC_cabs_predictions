"""Experiments around the XGBoost model.

Run from the repository root:

    python -m src.models.xgb_extras reference-check    # refit the committed reference models first
    python -m src.models.xgb_extras rescore            # saved validation predictions, scored again
    python -m src.models.xgb_extras rescore --with-test    # the saved 2024 predictions as well (no refit)
    python -m src.models.xgb_extras leaf-sizes         # rows per leaf by depth; where missing values are sent
    python -m src.models.xgb_extras carry-over         # every hour the carry-over changes, on the whole table
    python -m src.models.xgb_extras cross-service      # yellow / FHVHV, own-only vs own + other service
    python -m src.models.xgb_extras learning-curve     # accuracy, time and memory vs training size
    python -m src.models.xgb_extras sensitivity        # collect the native-missing / no-weather CV runs
    python -m src.models.xgb_extras compare            # combined-demand table against the other models

cross-service, learning-curve, sensitivity and compare use the locked settings in
reports/xgboost/pickups/locked_config.json unless --config says otherwise; the other commands do
not depend on them. Nothing here writes to reports/linear/. Comparing the data files with a second
copy of them is a separate, standalone script: src/models/xgb_data_check.py.
"""
import argparse
import gc
import json
import re
import subprocess
import sys
import threading
import time

import numpy as np
import pandas as pd

from src import evaluate
from src.models import xgb

LINEAR = xgb.ROOT / "reports/linear"
SERVICES = {"pickups_yellow": "Yellow taxi", "pickups_fhvhv": "High-volume ride-hail (FHVHV)"}
MONTHS = (1, 3, 6, 10)  # same windows as src/models/linear_extras.py, all ending 31 Oct 2023


def own_scores(scores, fold):
    return scores[(scores.population == "all") & (scores.model == "model") & (scores.fold == fold)].iloc[0]


# ------------------------------------------------------------------ reference check
def reference_check():
    """Refit the committed reference models on this machine's tables and compare with reports/linear.

    The historical mean depends only on the actual counts; linear regression and Lasso use every
    shared feature including weather. If all of them reproduce the published numbers, this
    machine's tables and libraries are equivalent to the ones behind them. The refits are scored
    with the evaluator's key-matched `score` and the published numbers with its prepared path, so
    agreement also covers the two ways of scoring.
    """
    from src.models import linear  # imported here: only this check needs the linear code
    target, rows = "pickups", []

    def compare(source, model, design, quantity, committed, reproduced):
        rows.append({"source": source, "model": model, "design": design, "quantity": quantity,
                     "committed": committed, "reproduced": reproduced, "abs_diff": abs(reproduced - committed)})

    history = xgb.eval_history(target)
    data = history[history.actual.notna()].reset_index(drop=True)
    cv = pd.concat([evaluate.historical_mean(data.iloc[tr], data.iloc[va], fold)
                    for fold, tr, va in evaluate.validation_splits(data)], ignore_index=True)
    fold, tr, te = evaluate.final_test_split(data)
    test = evaluate.historical_mean(data.iloc[tr], data.iloc[te], fold)
    committed = pd.read_csv(LINEAR / target / "historical_mean_scores.csv").set_index("split")
    cv_rows = committed.loc["cv", "n"]  # every model's pooled CV score must cover this many rows
    for split, pred, key in (("cv", cv, "pooled"), ("test", test, "test")):
        s = own_scores(evaluate.score(pred, data=data)["scores"], key)
        for quantity in ("rmse", "mae", "mase", "log_rmse", "n"):
            compare("historical_mean_scores.csv", "historical_mean", "actual counts only", f"{split}_{quantity}",
                    committed.loc[split, quantity], s[quantity])
    print(pd.DataFrame(rows).to_string(index=False), flush=True)

    df, numeric = linear.load(target)
    models = {"linear": 0.0, "lasso_0.0001": 1e-4}
    committed = pd.read_csv(LINEAR / target / "cv_scores.csv").set_index("model")
    batches, width = {name: [] for name in models}, None
    for fold, train, test_rows in evaluate.validation_splits(df):
        out, _, names = linear.run_split(df, numeric, train, test_rows, fold, target, models, [])
        width = len(names)
        for name in models:
            batches[name].append(out[name])
    label = f"linear.py as committed ({width} columns)"
    compare("cv_scores.csv", "linear", label, "design_columns", committed.loc["linear", "nonzero_coef"], width)
    for name in models:
        scores = evaluate.score(pd.concat(batches[name], ignore_index=True), data=history)["scores"]
        for f in "12345":
            compare("cv_scores.csv", name, label, f"rmse_fold_{f}", committed.loc[name, f"rmse_fold_{f}"],
                    own_scores(scores, f).rmse)
        pooled = own_scores(scores, "pooled")
        for quantity in ("rmse", "mae", "log_rmse", "log_mae", "mase"):
            compare("cv_scores.csv", name, label, f"pooled_{quantity}", committed.loc[name, f"pooled_{quantity}"],
                    pooled[quantity])
        compare("historical_mean_scores.csv (rows)", name, label, "pooled_n", cv_rows, pooled.n)
    table = pd.DataFrame(rows)
    table["rel_diff"] = table.abs_diff / table.committed.abs()
    xgb.REPORTS.mkdir(parents=True, exist_ok=True)
    table.to_csv(xgb.REPORTS / "reference_check.csv", index=False)
    print(table.to_string(index=False))
    print("\nlargest relative difference by model:")
    print(table.groupby("model", sort=False).rel_diff.max().to_string(float_format=lambda v: f"{v:.3e}"))


# ------------------------------------------------------------------ scoring check
SCORE_KEYS = {"scores": ["target", "fold", "population", "model"], **{key: ["target", "fold", key] for key in xgb.DIAGNOSTICS}}
# Largest relative difference at which re-scored tables still count as the stored ones. The two
# scoring paths differ by rounding (about 1e-15); another row, count or prediction shows far above this.
RESCORE_TOLERANCE = 1e-9


def table_gap(new, stored, keys):
    """Rows compared, and the largest absolute and relative difference between two score tables.

    Raises if the two tables do not hold the same rows, or a value is missing in only one of them.
    """
    columns = [c for c in new.columns if c not in keys and c in stored.columns and new[c].dtype.kind in "fiu"]
    both = new[keys + columns].merge(stored[keys + columns].astype({k: new[k].dtype for k in keys}), on=keys,
                                     how="outer", suffixes=("", "_stored"), indicator=True, validate="one_to_one")
    if (both._merge != "both").any():
        raise ValueError("the stored table holds different rows")
    a = both[columns].to_numpy(dtype=float)
    b = both[[f"{c}_stored" for c in columns]].to_numpy(dtype=float)
    if (np.isnan(a) != np.isnan(b)).any():
        raise ValueError("a value is missing in only one of the two tables")
    diff = np.nan_to_num(np.abs(a - b))
    scale = np.where(np.nan_to_num(np.abs(b)) > 0, np.abs(b), 1.0)
    return len(both), float(diff.max()), float((diff / scale).max())


def table_gaps(tables, stored, tolerance=None):
    """`table_gap` for the scores table and each diagnostic table, as {table: (rows, absolute, relative)}.

    With a tolerance, raises if a relative difference is larger: the tables are then not the stored ones.
    """
    gaps = {key: table_gap(tables[key], stored[key].astype({"fold": str}), keys) for key, keys in SCORE_KEYS.items()}
    worst = max(relative for _, _, relative in gaps.values())
    if tolerance is not None and worst > tolerance:
        raise ValueError(f"re-scored tables differ from the stored ones (largest relative difference {worst:.1e})")
    return gaps


def ordered_predictions(predictions, rows, fold):
    """One fold's saved log predictions as an array in the order of `rows`; the keys must be the same."""
    batch = predictions[predictions.fold == fold].reset_index(drop=True)
    rows = rows.reset_index(drop=True)
    if len(batch) != len(rows) or not ((batch.hour_utc == rows.hour_utc) & (batch.zone_id == rows.zone_id)
                                       & (batch.target == rows.target)).all():
        raise ValueError(f"fold {fold}: saved predictions are not the split rows in their order")
    return batch.y_pred_log.to_numpy()


def rescore(include_test=False):
    """Score the saved predictions of every run again and compare with the tables stored next to them.

    Each split is prepared with evaluate.prepare_fold and scored with evaluate.score_prepared in
    full mode, as `xgb cv` and `xgb final-test` do. Runs made before the team introduced that path
    stored the tables of the evaluator's key-matched `score`; a difference of rounding size shows
    that both give the same numbers. Only validation folds are read unless `include_test` is set.

    With `include_test` the saved 2024 predictions are scored again as well. Nothing is refitted
    and no prediction is made. If every re-scored table is the stored one (RESCORE_TOLERANCE), the
    tables are written to test_metrics.json, the team's layout for a final evaluation, and the
    one-day figure is drawn again with the team's current plot_day, for the day and zones recorded
    in settings_test.json. Otherwise the command stops before anything is written.
    """
    records, cache, reports = [], {}, []
    folders = sorted(d for d in xgb.REPORTS.iterdir() if (d / "cv_predictions").is_dir())
    for folder in folders:
        target = json.loads(next(iter(sorted(folder.glob("settings_*.json")))).read_text())["target"]
        if target not in cache:
            # Rows with an observed target in table order: the rows `xgb.load` gives the model.
            rows = pd.read_parquet(xgb.PROCESSED / f"features_{xgb.VERSION}_{target}.parquet", columns=xgb.SHARED)
            rows = rows[rows["actual"].notna()].reset_index(drop=True)
            history = xgb.eval_history(target)
            splits = [*evaluate.validation_splits(rows), evaluate.final_test_split(rows)]
            cache[target] = (rows, history, {fold: (train, test) for fold, train, test in splits}, {})
        rows, history, splits, prepared = cache[target]

        def scored(predictions, folds):
            for fold in folds:
                if fold not in prepared:
                    prepared[fold] = xgb.prepare(rows, *splits[fold], fold, history)
            values = [ordered_predictions(predictions, rows.iloc[splits[fold][1]], fold) for fold in folds]
            return evaluate.score_prepared([prepared[fold] for fold in folds], values, mode="full")

        def record(run, gaps, split):
            for key, (n, absolute, relative) in gaps.items():
                records.append({"folder": folder.name, "run": run, "split": split, "table": key, "rows": n,
                                "max_abs_diff": absolute, "max_rel_diff": relative})
            print(f"{folder.name:28s} {run:10s} {split:10s} largest relative difference "
                  f"{max(relative for _, _, relative in gaps.values()):.1e}", flush=True)

        for path in sorted((folder / "cv_predictions").glob("*.parquet")):
            run = path.stem
            tables = scored(pd.read_parquet(path), list("12345"))
            stored = {"scores": pd.read_csv(folder / f"cv_eval_{run}.csv"),
                      **{key: pd.read_csv(folder / f"cv_{key}_{run}.csv") for key in xgb.DIAGNOSTICS}}
            record(run, table_gaps(tables, stored), "validation")
        if include_test and (folder / "test_predictions.parquet").exists():
            predictions = pd.read_parquet(folder / "test_predictions.parquet")
            tables = scored(predictions, ["test"])
            record("test", table_gaps(tables, xgb.final_tables(folder), RESCORE_TOLERANCE), "test")
            reports.append((folder, target, predictions, tables, history))
    if reports:  # every re-scored 2024 table is the stored one; only now is anything written
        import matplotlib
        matplotlib.use("Agg")
        from matplotlib import pyplot
    for folder, target, predictions, tables, history in reports:
        xgb.write_metrics(folder / "test_metrics.json", tables)
        settings = json.loads((folder / "settings_test.json").read_text())
        fig, _ = evaluate.plot_day(predictions, day=settings["plot_day"], target=target, fold="test",
                                   zones=settings["plot_zones"], data=history)
        fig.savefig(folder / "test_day.png", dpi=150)
        pyplot.close(fig)
        print(f"{folder.name:28s} wrote test_metrics.json and test_day.png", flush=True)
    table = pd.DataFrame(records)
    table.to_csv(xgb.REPORTS / "scorer_check.csv", index=False)
    print(f"{table.groupby(['folder', 'run', 'split']).ngroups} runs, {len(table)} tables, "
          f"{int(table.rows.sum()):,} table rows; largest absolute difference {table.max_abs_diff.max():.2e}, "
          f"largest relative difference {table.max_rel_diff.max():.2e}")


# ------------------------------------------------------------------ cross-service
def cross_service(config, seeds):
    """Four CV runs per seed: each single-service target with and without the other service's history."""
    name = xgb.read_config(config)["name"]
    for seed in seeds:
        label = name if seed == seeds[0] else f"{name}_s{seed}"
        for target in SERVICES:
            for flags in (["--no-other-service"], []):
                xgb.main(["cv", "--target", target, "--config", config, "--name", label, "--seed", str(seed), *flags])
                gc.collect()
    records, per_seed = [], []
    for target, title in SERVICES.items():
        own = pd.read_csv(xgb.REPORTS / f"{target}_no_other" / "cv_scores.csv").set_index("model")
        both = pd.read_csv(xgb.REPORTS / target / "cv_scores.csv").set_index("model")
        for seed in seeds:
            label = name if seed == seeds[0] else f"{name}_s{seed}"
            a, b = own.loc[label], both.loc[label]
            row = {"target": title, "model": "XGBoost", "setting": label,
                   "rmse_own_only": a.pooled_rmse, "rmse_with_other": b.pooled_rmse,
                   "change_rmse": b.pooled_rmse - a.pooled_rmse,
                   "change_pct": 100 * (b.pooled_rmse - a.pooled_rmse) / a.pooled_rmse,
                   "mae_own_only": a.pooled_mae, "mae_with_other": b.pooled_mae}
            per_seed.append({**row, "seed": seed, "n": int(a.n), "n_with_other": int(b.n),
                             **{f"change_fold_{f}": b[f"rmse_fold_{f}"] - a[f"rmse_fold_{f}"] for f in "12345"}})
            if seed == seeds[0]:
                records.append(row)
    table = pd.DataFrame(records)  # same columns as reports/linear/cross_service.csv
    table.to_csv(xgb.REPORTS / "cross_service.csv", index=False)
    pd.DataFrame(per_seed).to_csv(xgb.REPORTS / "cross_service_detail.csv", index=False)
    show = table[["target", "model", "setting", "rmse_own_only", "rmse_with_other", "change_rmse", "change_pct"]]
    (xgb.REPORTS / "cross_service.md").write_text(show.round(3).to_markdown(index=False) + "\n")
    print(pd.DataFrame(per_seed).round(4).to_string(index=False))


# ------------------------------------------------------------------ training size and cost
class RssSampler:
    """Peak resident memory of this process, sampled in a background thread.

    Resident set size counts native allocations (XGBoost's histograms and quantised matrix), which
    tracemalloc does not see, so these numbers are not on the same footing as
    reports/linear/pickups/learning_curve.csv.
    """

    def __init__(self, interval=0.02):
        import psutil
        self.process, self.interval, self.peak = psutil.Process(), interval, 0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def now(self):
        return self.process.memory_info().rss

    def _run(self):
        while not self._stop.is_set():
            self.peak = max(self.peak, self.now())
            time.sleep(self.interval)

    def start(self):
        self.peak = self.now()
        self._thread.start()
        return self

    def take_peak(self):
        """Peak since the last call (or start), then start a new window."""
        peak, self.peak = max(self.peak, self.now()), self.now()
        return peak

    def stop(self):
        self._stop.set()
        self._thread.join()


def fit_size(months, config_path, out):
    """One training window in this (fresh) process; the parent command collects the JSON lines."""
    config = xgb.read_config(config_path)
    df = xgb.load("pickups")
    features = xgb.feature_columns(df.columns, "pickups")
    *_, (fold, _, val) = evaluate.validation_splits(df)  # validate on November 2023 (fold 5)
    local = df.hour_utc.dt.tz_convert("America/New_York").dt.tz_localize(None)
    end = pd.Timestamp("2023-11-01")
    start = end - pd.DateOffset(months=months)
    train = np.flatnonzero(((local >= start) & (local < end)).to_numpy())
    # Keep only this run's rows so the full table does not sit in memory during the measurement.
    df = df.iloc[np.concatenate([train, val])].reset_index(drop=True)
    train, val = np.arange(len(train)), np.arange(len(train), len(df))
    gc.collect()
    mb = 2 ** 20
    sampler = RssSampler().start()
    before = sampler.take_peak()
    t0 = time.perf_counter()
    encoder = xgb.CategoryEncoder().fit(df.iloc[train])
    X = encoder.transform(df.iloc[train][features])
    model = xgb.make_model(config["params"], config["n_estimators"], config["seed"], config["threads"])
    model.fit(X, df["y"].to_numpy()[train], verbose=False)
    fit_seconds = time.perf_counter() - t0
    fit_peak = sampler.take_peak()
    del X
    t0 = time.perf_counter()
    pred = model.predict(encoder.transform(df.iloc[val][features])).astype(np.float64)
    predict_seconds = time.perf_counter() - t0
    predict_peak = sampler.take_peak()
    sampler.stop()
    process_peak = xgb.peak_rss_mb()  # read before scoring, which has its own memory needs
    # Scored by key against the shared rows: the MASE denominator then comes from the fold's whole
    # January-October training period whatever window the model was fitted on, as for the linear curve.
    s = own_scores(evaluate.score(evaluate.prediction_batch(df.iloc[val], pred, fold),
                                  data=xgb.eval_history("pickups"))["scores"], fold)
    record = {"model": config["name"], "train_months": months, "train_start": str(start.date()),
              "n_train": len(train), "n_val": len(val), "rmse": s.rmse, "mae": s.mae, "log_rmse": s.log_rmse,
              "log_mae": s.log_mae, "mase": s.mase, "fit_seconds": fit_seconds, "predict_seconds": predict_seconds,
              "rss_before_fit_mb": before / mb, "fit_peak_rss_mb": fit_peak / mb,
              "fit_rss_increase_mb": (fit_peak - before) / mb, "predict_peak_rss_mb": predict_peak / mb,
              "process_peak_rss_mb": process_peak, "n_estimators": config["n_estimators"],
              "threads": config["threads"]}
    with open(out, "a") as handle:
        handle.write(json.dumps(record) + "\n")
    print(record, flush=True)


def learning_curve(config, repeats):
    """Each window `repeats` times, every run in its own process so peak memory starts from zero."""
    out = xgb.REPORTS / "pickups"
    raw = out / "learning_curve_runs.jsonl"
    raw.unlink(missing_ok=True)
    for months in MONTHS:
        for _ in range(repeats):
            subprocess.run([sys.executable, "-m", "src.models.xgb_extras", "fit-size", "--months", str(months),
                            "--config", config, "--out", str(raw)], check=True, cwd=xgb.ROOT)
    runs = pd.read_json(raw, lines=True)
    runs.to_csv(out / "learning_curve_runs.csv", index=False)
    raw.unlink()
    keys = ["model", "train_months", "train_start", "n_train", "n_val", "n_estimators", "threads"]
    accuracy = ["rmse", "mae", "log_rmse", "log_mae", "mase"]
    if runs.groupby(keys)[accuracy].nunique().max().max() != 1:
        raise ValueError("repeated runs of one window gave different predictions")
    costs = ["fit_seconds", "predict_seconds", "rss_before_fit_mb", "fit_peak_rss_mb", "fit_rss_increase_mb",
             "predict_peak_rss_mb", "process_peak_rss_mb"]
    g = runs.groupby(keys, sort=False)
    table = g[accuracy].first().join(g[costs].median())
    table["fit_seconds_min"], table["fit_seconds_max"] = g.fit_seconds.min(), g.fit_seconds.max()
    table["repeats"] = g.size()
    table["memory_method"] = "process RSS sampled every 20 ms (psutil), includes native XGBoost memory"
    table = table.reset_index()
    env = xgb.environment()
    table["hardware"] = f"{env.get('cpu', env['machine'])}, {env.get('ram_gb', '?')} GB, python {env['machine']}" + \
                        (" under Rosetta 2" if env.get("rosetta_translated") else "")
    table.to_csv(out / "learning_curve.csv", index=False)
    plot_learning(table, out / "learning_curve.png")
    print(table.drop(columns=["memory_method", "hardware"]).round(3).to_string(index=False))


def plot_learning(table, path):
    """Accuracy, time and memory on three panels (never two scales on one axis).

    The memory panel has two series in the same unit: the process's peak while fitting, and the
    part of it that was added during the fit. Only the ends of each line are labelled; every
    value is in learning_curve.csv.
    """
    from src.models.xgb_tune import BLUE, MARKER, MUTED, RAMP5, pyplot, style
    plt = pyplot()
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.8))
    panels = [("Validation RMSE, November 2023 (pickups)", "{:.2f}", [("rmse", BLUE, None)]),
              ("Training time (seconds, median of the repeats)", "{:.0f}", [("fit_seconds", BLUE, None)]),
              ("Resident memory while training (MB)", "{:,.0f}",
               [("fit_peak_rss_mb", RAMP5[4], "Peak of the process"),
                ("fit_rss_increase_mb", BLUE, "Added during the fit")])]
    months = table.train_months.to_numpy()
    for ax, (title, fmt, series) in zip(axes, panels):
        for column, color, label in series:
            values = table[column].to_numpy()
            ax.plot(months, values, color=color, linewidth=2, label=label, **MARKER)
            rising = values[-1] > values[0]  # put the label on the side the line does not cross
            for i in (0, -1):
                ax.annotate(fmt.format(values[i]), (months[i], values[i]), textcoords="offset points",
                            xytext=(-6 if rising else 6, 6), ha="right" if rising else "left", color=MUTED, fontsize=8)
        ax.set_title(title, loc="left")
        ax.set_xticks(list(months))
        ax.set_xlabel("Training months (ending 31 Oct 2023)")
        ax.margins(x=0.14, y=0.2)
        ax.yaxis.set_major_formatter("{x:,.0f}")
        if series[0][0] != "rmse":
            ax.set_ylim(bottom=0)
        if len(series) > 1:
            ax.legend(frameon=False, loc="upper left", labelcolor=MUTED)
        style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ------------------------------------------------------------------ leaf sizes
def leaf_sizes(depths=(6, 10), trees=100):
    """Training rows per leaf on fold 1 at two depths, with every other setting at its default.

    For squared error each row's Hessian is 1, so a leaf's cover (sum of Hessians) is its number
    of training rows: the quantity min_child_weight bounds and reg_lambda is added to.
    """
    df = xgb.load("pickups")
    features = xgb.feature_columns(df.columns, "pickups")
    fold, train, test = next(iter(evaluate.validation_splits(df)))
    rows = []
    for depth in depths:
        config = {"name": f"depth_{depth}", "params": {**xgb.DEFAULT_PARAMS, "max_depth": depth},
                  "n_estimators": trees, "seed": xgb.SEED, "threads": xgb.THREADS}
        nodes = xgb.fit_split(df, features, train, test, config)["model"].get_booster().trees_to_dataframe()
        cover = nodes.loc[nodes.Feature == "Leaf", "Cover"]
        rows.append({"max_depth": depth, "trees": trees, "fold": fold, "n_train": len(train),
                     "leaves_per_tree": len(cover) / trees, "median_rows_per_leaf": cover.median(),
                     **{f"share_of_leaves_under_{k}_rows": (cover < k).mean() for k in (10, 100, 1000)},
                     **{f"share_of_rows_in_leaves_under_{k}": cover[cover < k].sum() / cover.sum() for k in (10, 100, 1000)}})
    table = pd.DataFrame(rows)
    table.to_csv(xgb.REPORTS / "pickups" / "leaf_sizes.csv", index=False)
    print(table.round(4).T.to_string())


def missing_branches():
    """Which child receives a missing value at each split of the untuned fold-5 model, per input.

    Fitted without the carry-over, i.e. on training rows (January-October 2023) in which the lag
    columns are never missing. In `trees_to_dataframe`, `Yes` is the child for values below the
    split point, `No` the child for values at or above it, and `Missing` the child for missing values.
    """
    df = xgb.load("pickups", gap_fill=False)
    features = xgb.feature_columns(df.columns, "pickups")
    *_, (fold, train, test) = evaluate.validation_splits(df)
    nodes = xgb.fit_split(df, features, train, test, xgb.read_config())["model"].get_booster().trees_to_dataframe()
    splits = nodes[~nodes.Feature.isin(["Leaf", *xgb.CATEGORICAL])]
    table = splits.groupby("Feature").agg(splits=("ID", "size")).join(
        (splits.Missing == splits.No).groupby(splits.Feature).mean().rename("share_missing_sent_to_upper_side"))
    table["missing_in_training_rows"] = df.iloc[train][table.index].isna().sum()
    table["missing_in_validation_rows"] = df.iloc[test][table.index].isna().sum()
    table = table.sort_values("splits", ascending=False).rename_axis("feature").reset_index()
    table.insert(0, "fold", fold)
    table.to_csv(xgb.REPORTS / "pickups_native_na" / "missing_branches.csv", index=False)
    print(table.to_string(index=False))


def carry_over_hours():
    """Every hour in which the carry-over changes an input, on the whole combined-pickups table.

    The row each filled value has to come from is worked out here, separately from
    xgb.carry_over_gaps: the same zone, at the latest earlier hour at which that input is not
    missing in every zone. For a pickup lag (y_lag_k) the count behind the copied value is traced
    as well: the same zone's count k hours before the row that was read. Stops if a value that was
    present before is different afterwards, if a filled value is not the value of that earlier row
    (or, for a pickup lag, not that count), or if a difference column is not the difference of its
    filled parts.
    """
    path = xgb.PROCESSED / f"features_{xgb.VERSION}_pickups.parquet"
    raw = pd.read_parquet(path)
    df, _ = xgb.carry_over_gaps(raw.copy())
    hour_code, hours = pd.factorize(raw["hour_utc"], sort=True)
    zone_code, zones = pd.factorize(raw["zone_id"], sort=True)
    if len(raw) != len(hours) * len(zones):
        raise ValueError("the table is not one row per zone and hour")
    position = np.empty((len(hours), len(zones)), dtype=np.int64)  # table row of each (hour, zone)
    position[hour_code, zone_code] = np.arange(len(raw))
    filled, newest = {}, np.full(len(hours), -1)  # newest: the latest hour a filled value was read from
    count_read = np.full(len(hours), -1)          # the latest hour whose count a filled pickup lag carries
    y = raw["y"].to_numpy()
    for column in df.columns:
        if df[column].dtype.kind != "f" or column in xgb.NOT_FEATURES:
            continue
        before, after = raw[column].to_numpy(), df[column].to_numpy()
        present = ~np.isnan(before)
        if not np.array_equal(before[present], after[present]):
            raise ValueError(f"{column}: the carry-over changed a value that was present")
        if not (~present & ~np.isnan(after)).any():
            continue
        filled[column] = ~present & ~np.isnan(after)
        gap = np.flatnonzero(np.isnan(before[position]).all(axis=1))  # hours with no value in any zone
        if column in xgb.DERIVED:
            a, b = xgb.DERIVED[column]
            rows = position[gap].ravel()
            if not np.array_equal(after[rows], df[a].to_numpy()[rows] - df[b].to_numpy()[rows], equal_nan=True):
                raise ValueError(f"{column}: not the difference of its filled parts")
            continue
        usable = np.setdiff1d(np.arange(len(hours)), gap)
        source = np.searchsorted(usable, gap) - 1  # index in `usable` of the latest usable hour before each gap
        expected = np.full((len(gap), len(zones)), np.nan, dtype=before.dtype)
        expected[source >= 0] = before[position[usable[source[source >= 0]]]]  # nothing earlier: stays missing
        if not np.array_equal(after[position[gap]], expected, equal_nan=True):
            raise ValueError(f"{column}: a filled value is not the same zone's value at the latest earlier hour")
        changed = filled[column][position[gap]].any(axis=1) & (source >= 0)
        newest[gap[changed]] = np.maximum(newest[gap[changed]], usable[source[changed]])
        lag = re.fullmatch(r"y_lag_(\d+)", column)
        if lag:
            counted = usable[source[changed]] - int(lag.group(1))  # the hour the copied lag points at
            if (counted < 0).any() or not np.array_equal(after[position[gap[changed]]], y[position[counted]],
                                                         equal_nan=True):
                raise ValueError(f"{column}: a filled value is not the same zone's count at the hour it points at")
            count_read[gap[changed]] = np.maximum(count_read[gap[changed]], counted)
    filled = pd.DataFrame(filled)
    rows = filled.any(axis=1).to_numpy()
    changed_hours = df.loc[rows, "hour_utc"].reset_index(drop=True)
    scored = df.loc[rows, "actual"].notna().reset_index(drop=True)
    by_hour = filled[rows].reset_index(drop=True).groupby(changed_hours)
    table = pd.DataFrame({"zones_changed": by_hour.size(), "scored_rows": scored.groupby(changed_hours).sum(),
                          "inputs_filled": by_hour.any().apply(lambda r: " ".join(r.index[r]), axis=1)})
    table.index.name = "hour_utc"
    table.insert(0, "hour_local", table.index.tz_convert("America/New_York").strftime("%Y-%m-%d %H:%M %Z"))
    read = pd.Series(hours[newest[hours.get_indexer(table.index)]], index=table.index)
    table["latest_row_read_utc"] = read
    table["hours_back"] = ((table.index - read) / pd.Timedelta(hours=1)).astype(int)
    counted = count_read[hours.get_indexer(table.index)]
    table["count_read_utc"] = pd.Series(hours[np.maximum(counted, 0)], index=table.index).where(counted >= 0)
    if (newest[hours.get_indexer(table.index)] < 0).any() or (table.hours_back < 1).any():
        raise ValueError("a changed hour was not filled from an earlier hour")
    table.reset_index().to_csv(xgb.REPORTS / "carry_over_hours.csv", index=False)
    print(table.to_string())
    print(f"{len(table)} hours changed, {int((table.scored_rows > 0).sum())} of them scored; "
          f"{len(df) - int(rows.sum()):,} of {len(df):,} rows untouched; every filled value was read from an "
          f"earlier row of the same zone (newest row read: {table.hours_back.min()} to {table.hours_back.max()} "
          f"hours before the changed hour); filled pickup lags carry the counts of "
          f"{sorted(str(h) for h in table.count_read_utc.dropna().unique())}")


# ------------------------------------------------------------------ collected tables
def sensitivity(config):
    """Locked model against the same settings with one thing changed (five-fold CV, same rows)."""
    name = xgb.read_config(config)["name"]
    variants = {"locked": "pickups", "native missing values (no carry-over)": "pickups_native_na",
                "no weather (wx_*)": "pickups_no_wx", "with month": "pickups_with_month"}
    rows, base = [], None
    for label, folder in variants.items():
        path = xgb.REPORTS / folder / "cv_scores.csv"
        if not path.exists() or name not in pd.read_csv(path).model.tolist():
            continue
        r = pd.read_csv(path).set_index("model").loc[name]
        settings = json.loads((xgb.REPORTS / folder / f"settings_{name}.json").read_text())
        base = r.pooled_rmse if base is None else base
        rows.append({"variant": label, "n_features": settings["n_features"], "n": int(r.n),
                     "pooled_rmse": r.pooled_rmse, "change_rmse": r.pooled_rmse - base,
                     "change_pct": 100 * (r.pooled_rmse - base) / base, "pooled_mae": r.pooled_mae,
                     "pooled_log_rmse": r.pooled_log_rmse, **{f"rmse_fold_{f}": r[f"rmse_fold_{f}"] for f in "12345"}})
    table = pd.DataFrame(rows)
    table.to_csv(xgb.REPORTS / "pickups" / "sensitivity.csv", index=False)
    print(table.round(4).to_string(index=False))


def count_rmse(batch, actual):
    """Pickup-count RMSE of one prediction batch against aligned actual counts."""
    return float(np.sqrt(xgb.squared_error_sum(actual, batch["y_pred_log"].to_numpy()) / len(batch)))


def compare(config):
    """Combined demand, same feature version, folds and rows: XGBoost against the other models.

    Linear regression, Lasso and the historical mean come from reports/linear (the team's published
    numbers). `reproduced_rmse` is this machine's refit of the committed linear code (reference-check).
    """
    name = xgb.read_config(config)["name"]
    out = xgb.REPORTS / "pickups"
    ours = pd.read_csv(out / "cv_scores.csv").set_index("model")
    native = xgb.REPORTS / "pickups_native_na" / "cv_scores.csv"
    native = pd.read_csv(native).set_index("model") if native.exists() else pd.DataFrame()
    theirs = pd.read_csv(LINEAR / "pickups" / "cv_scores.csv").set_index("model")
    mean = pd.read_csv(LINEAR / "pickups" / "historical_mean_scores.csv").set_index("split")
    check = xgb.REPORTS / "reference_check.csv"
    redo = pd.read_csv(check) if check.exists() else pd.DataFrame(columns=["model", "design", "quantity", "reproduced"])
    redo = redo[redo.design.astype(str).str.startswith(("actual counts", "linear.py as committed"))]

    def reproduced(model, quantity):
        hit = redo[(redo.model == model) & (redo.quantity == quantity)]
        return hit.reproduced.iloc[0] if len(hit) else np.nan

    # Per-fold RMSE of the historical mean (reports/linear only stores the pooled value).
    data = xgb.load("pickups", gap_fill=False)
    mean_folds = {f"rmse_fold_{fold}": count_rmse(evaluate.historical_mean(data.iloc[tr], data.iloc[va], fold),
                                                  data["actual"].to_numpy()[va])
                  for fold, tr, va in evaluate.validation_splits(data)}
    rows = [{"model": "Historical mean", "source": "reports/linear/pickups/historical_mean_scores.csv",
             "n": int(mean.loc["cv", "n"]), "pooled_rmse": mean.loc["cv", "rmse"], "pooled_mae": mean.loc["cv", "mae"],
             "pooled_log_rmse": mean.loc["cv", "log_rmse"], "pooled_mase": mean.loc["cv", "mase"],
             "reproduced_rmse": reproduced("historical_mean", "cv_rmse"), **mean_folds}]
    for label, key in (("Linear regression", "linear"), ("Lasso (alpha 1e-4)", "lasso_0.0001")):
        r = theirs.loc[key]
        rows.append({"model": label, "source": "reports/linear/pickups/cv_scores.csv", "n": int(mean.loc["cv", "n"]),
                     "pooled_rmse": r.pooled_rmse, "pooled_mae": r.pooled_mae, "pooled_log_rmse": r.pooled_log_rmse,
                     "pooled_mase": r.pooled_mase, "reproduced_rmse": reproduced(key, "pooled_rmse"),
                     **{f"rmse_fold_{f}": r[f"rmse_fold_{f}"] for f in "12345"}})
    xgb_rows = [("XGBoost, library defaults, native missing values", native, "default", "reports/xgboost/pickups_native_na"),
                ("XGBoost, library defaults", ours, "default", "reports/xgboost/pickups"),
                (f"XGBoost, {name}, native missing values", native, name, "reports/xgboost/pickups_native_na"),
                (f"XGBoost, {name} (locked)", ours, name, "reports/xgboost/pickups")]
    for label, table, key, source in xgb_rows:
        if key in table.index:
            r = table.loc[key]
            rows.append({"model": label, "source": f"{source}/cv_scores.csv", "n": int(r.n),
                         "pooled_rmse": r.pooled_rmse, "pooled_mae": r.pooled_mae,
                         "pooled_log_rmse": r.pooled_log_rmse, "pooled_log_mae": r.pooled_log_mae,
                         "pooled_mase": r.pooled_mase, **{f"rmse_fold_{f}": r[f"rmse_fold_{f}"] for f in "12345"}})
    table = pd.DataFrame(rows)
    lasso = theirs.loc["lasso_0.0001", "pooled_rmse"]
    table["rmse_minus_lasso"] = table.pooled_rmse - lasso
    table["pct_vs_lasso"] = 100 * (table.pooled_rmse - lasso) / lasso
    table.to_csv(out / "comparison_cv.csv", index=False)
    print(table.drop(columns="source").round(4).to_string(index=False))
    # Weekly seasonal naive needs a count 168 hours earlier, so it is compared on the rows that have one.
    r = ours.loc[name]
    common = pd.DataFrame([
        {"model": f"XGBoost, {name} (locked)", "rows": "common", "n": int(r.common_n),
         "excluded": int(r.common_excluded), "rmse": r.common_rmse, "mae": r.common_mae},
        {"model": "Weekly seasonal naive (same zone, 168 h earlier)", "rows": "common", "n": int(r.common_n),
         "excluded": int(r.common_excluded), "rmse": r.weekly_common_rmse, "mae": r.weekly_common_mae}])
    common.to_csv(out / "comparison_cv_weekly.csv", index=False)
    print(common.round(4).to_string(index=False))
    compare_test(name)


def compare_test(name):
    """2024 test rows: the locked XGBoost model next to the published linear, Lasso and baseline numbers."""
    out = xgb.REPORTS / "pickups"
    if not xgb.final_scores_file(out):
        return
    mean = pd.read_csv(LINEAR / "pickups" / "historical_mean_scores.csv").set_index("split")
    rows = [{"model": "Historical mean", "rows": "all", "n": int(mean.loc["test", "n"]), "excluded": 0,
             "rmse": mean.loc["test", "rmse"], "mae": mean.loc["test", "mae"], "log_rmse": mean.loc["test", "log_rmse"],
             "mase": mean.loc["test", "mase"], "source": "reports/linear/pickups/historical_mean_scores.csv"}]
    # (label, folder, file suffix, required): a missing published model stops the comparison.
    sources = [("Linear regression", LINEAR / "pickups", "_linear", True),
               ("Lasso (alpha 1e-4)", LINEAR / "pickups", "_lasso_0.0001", True),
               (f"XGBoost, {name}, native missing values", xgb.REPORTS / "pickups_native_na", "", False),
               (f"XGBoost, {name} (locked)", out, "", True)]
    weekly = source = None
    for label, folder, suffix, required in sources:
        if not required and not xgb.final_scores_file(folder, suffix):
            continue
        scores = xgb.final_tables(folder, suffix)["scores"]
        source = str(xgb.final_scores_file(folder, suffix).relative_to(xgb.ROOT))
        for population in ("all", "common"):
            r = scores[(scores.population == population) & (scores.model == "model")].iloc[0]
            rows.append({"model": label, "rows": population, "n": int(r.n), "excluded": int(r.excluded), "rmse": r.rmse,
                         "mae": r.mae, "log_rmse": r.log_rmse, "log_mae": r.log_mae, "mase": r.mase, "source": source})
        weekly = scores[(scores.population == "common") & (scores.model == "weekly")].iloc[0]
    rows.append({"model": "Weekly seasonal naive (same zone, 168 h earlier)", "rows": "common", "n": int(weekly.n),
                 "excluded": int(weekly.excluded), "rmse": weekly.rmse, "mae": weekly.mae,
                 "log_rmse": weekly.log_rmse, "log_mae": weekly.log_mae, "mase": weekly.mase, "source": source})
    table = pd.DataFrame(rows)
    lasso = table[(table.model == "Lasso (alpha 1e-4)") & (table.rows == "all")].rmse.iloc[0]
    on_all = table.rows == "all"
    table.loc[on_all, "pct_vs_lasso"] = 100 * (table.loc[on_all, "rmse"] - lasso) / lasso
    table.to_csv(out / "comparison_test.csv", index=False)
    print(table.drop(columns="source").round(4).to_string(index=False))
    test_breakdown()


BREAKDOWNS = {"borough": "Borough", "demand": "Demand level (bands from training data)",
              "busy": "Unusually busy periods (threshold from training data)", "local_hour": "New York local hour"}


def test_breakdown():
    """The evaluator's 2024 breakdowns for the locked model, next to the published Lasso ones (same rows)."""
    out = xgb.REPORTS / "pickups"
    ours, theirs = xgb.final_tables(out), xgb.final_tables(LINEAR / "pickups", "_lasso_0.0001")
    rows = []
    for key in BREAKDOWNS:
        lasso = theirs[key][[key, "n", "rmse", "mae"]].rename(
            columns={"n": "n_lasso", "rmse": "lasso_rmse", "mae": "lasso_mae"})
        merged = ours[key][[key, "n", "mean_actual", "rmse", "mae", "log_rmse", "mase"]].merge(lasso, on=key, how="left")
        if not (merged.n == merged.n_lasso).all():
            raise ValueError(f"{key}: the Lasso breakdown covers different rows")
        merged = merged.drop(columns="n_lasso")
        merged["rmse_pct_vs_lasso"] = 100 * (merged.rmse - merged.lasso_rmse) / merged.lasso_rmse
        merged.insert(0, "dimension", key)
        rows.append(merged.rename(columns={key: "level"}))
    table = pd.concat(rows, ignore_index=True)
    table.to_csv(out / "test_breakdown.csv", index=False)
    print(table[table.dimension != "local_hour"].round(3).to_string(index=False))
    plot_local_hour(table[table.dimension == "local_hour"], out / "test_local_hour.png")


def plot_local_hour(table, path):
    """2024 test RMSE by New York local hour: locked XGBoost and the published Lasso."""
    from src.models.xgb_tune import BLUE, MUTED, ORANGE, pyplot, style
    plt = pyplot()
    table = table.assign(hour=table.level.astype(int)).sort_values("hour")
    fig, ax = plt.subplots(figsize=(7.4, 3.9))
    series = [("rmse", BLUE, "XGBoost (locked)")]
    if "lasso_rmse" in table:
        series.append(("lasso_rmse", ORANGE, "Lasso (alpha 1e-4)"))
    for column, color, label in series:
        ax.plot(table.hour, table[column], color=color, linewidth=2, solid_capstyle="round", label=label)
        ax.annotate(label, (table.hour.iloc[-1], table[column].iloc[-1]), textcoords="offset points",
                    xytext=(6, 0), va="center", color=MUTED, fontsize=8)
    ax.set_xticks(range(0, 24, 3), [f"{h:02d}:00" for h in range(0, 24, 3)])
    ax.set_xlim(-0.5, 28.5)
    ax.set_ylim(bottom=0)
    ax.set_xlabel("New York local hour of the forecast")
    ax.set_ylabel("RMSE (pickups)")
    ax.set_title("2024 test error by local hour, all zones", loc="left")
    ax.legend(frameon=False, loc="upper left", labelcolor=MUTED)
    style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = p.add_subparsers(dest="command", required=True)
    commands.add_parser("reference-check")
    commands.add_parser("rescore").add_argument(
        "--with-test", action="store_true",
        help="also score the saved 2024 predictions again (no refit); if the tables are the stored ones, "
             "write test_metrics.json and redraw test_day.png")
    commands.add_parser("leaf-sizes")
    commands.add_parser("carry-over")
    for name in ("cross-service", "learning-curve", "sensitivity", "compare", "fit-size"):
        commands.add_parser(name).add_argument("--config", default=str(xgb.LOCKED))
    commands.choices["cross-service"].add_argument("--seeds", type=int, nargs="+", default=[xgb.SEED])
    commands.choices["learning-curve"].add_argument("--repeats", type=int, default=3)
    commands.choices["fit-size"].add_argument("--months", type=int, required=True)
    commands.choices["fit-size"].add_argument("--out", required=True)
    args = p.parse_args(argv)
    if args.command == "reference-check":
        reference_check()
    elif args.command == "rescore":
        rescore(args.with_test)
    elif args.command == "leaf-sizes":
        leaf_sizes()
        missing_branches()
    elif args.command == "carry-over":
        carry_over_hours()
    elif args.command == "cross-service":
        cross_service(args.config, args.seeds)
    elif args.command == "learning-curve":
        learning_curve(args.config, args.repeats)
    elif args.command == "fit-size":
        fit_size(args.months, args.config, args.out)
    elif args.command == "sensitivity":
        sensitivity(args.config)
    else:
        compare(args.config)


if __name__ == "__main__":
    main()
