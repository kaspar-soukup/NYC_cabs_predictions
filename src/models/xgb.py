"""Model 5: XGBoost on the shared v1 features.

Run from the repository root:

    python -m src.models.xgb smoke                       # one fold: fit -> predict -> score, prints checks only
    python -m src.models.xgb cv                          # 5-fold CV with XGBoost's default settings
    python -m src.models.xgb cv --config reports/xgboost/pickups/locked_config.json
    python -m src.models.xgb cv --target pickups_yellow --no-other-service --config <file>
    python -m src.models.xgb cv --native-missing         # ablation: no carry-over on the repeated hour
    python -m src.models.xgb final-test                  # refit on 2023, score 2024 with the locked config

The model is XGBRegressor(objective="reg:squarederror", tree_method="hist") trained on
y = log1p(pickups). zone_id and borough are categorical features whose category lists are
learned from each split's training rows. Missing values stay NaN and XGBoost routes them itself,
with one exception: lags that fall on the repeated autumn clock-change hour are missing in every
zone at once, and take the last observed value instead (see carry_over_gaps).
Predictions stay on the log scale and are scored with the shared src.evaluate package: each split
is prepared once (evaluate.prepare_fold) and scored with evaluate.score_prepared. That path does
not check row keys or coverage, so check_coverage does it here before anything is scored.
Outputs go to reports/xgboost/<target>[_no_other][_no_wx][_with_month][_native_na]/.
"""
import argparse
import json
import os
import platform
import resource
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost

from src import evaluate
from src.features.build_features import PROCESSED, VERSION

ROOT = Path(__file__).resolve().parents[2]
REPORTS = ROOT / "reports/xgboost"
TARGETS = ["pickups", "pickups_yellow", "pickups_fhvhv"]
LOCKED = REPORTS / "pickups" / "locked_config.json"

# Keys and labels: never features.
NOT_FEATURES = {"hour_utc", "target", "actual", "y", "feature_version"}
# What the shared evaluator reads from a split (docs/evaluation-data-contract.md).
SHARED = ["target", "hour_utc", "zone_id", "actual", "borough"]
# Tables of a final evaluation, as evaluate.score_prepared(mode="full") names them.
DIAGNOSTICS = ("borough", "local_hour", "demand", "busy")
# Left out by default. Under expanding-window CV the validation month is always later than every
# training month, so a tree can only treat it as "the last training month"; in the 2024 test the
# same column would instead replay month effects learned from the single year 2023. CV cannot
# tell us whether that helps, so the column is not used (use --with-month for the ablation).
MONTH = "month"
CATEGORICAL = ["zone_id", "borough"]
PREDICTION_KEYS = ["target", "fold", "hour_utc", "zone_id"]
# Differences of other columns (src/features/build_features.py); recomputed after the carry-over.
DERIVED = {"y_momentum": ("y_lag_1", "y_lag_2"), "y_ratio_1_24": ("y_lag_1", "y_roll_24")}

# XGBoost's own defaults, written out so the untuned starting point is on record
# (tests/test_xgb.py checks them against the installed library).
DEFAULT_PARAMS = {"learning_rate": 0.3, "max_depth": 6, "min_child_weight": 1.0, "subsample": 1.0,
                  "colsample_bytree": 1.0, "reg_alpha": 0.0, "reg_lambda": 1.0}
DEFAULT_TREES = 100
TUNED = tuple(DEFAULT_PARAMS)  # the seven tree settings searched, plus the number of trees
SEED = 0
THREADS = 8
# Same day and zones as reports/linear (Midtown Center, JFK Airport, East Village).
PLOT_DAY = "2024-03-14"
PLOT_ZONES = [161, 132, 79]


# ------------------------------------------------------------------ data and features
def carry_over_gaps(df):
    """Fill inputs that are missing in every zone at once with their last observed value.

    On the autumn clock change the local hour 01:00-02:00 happens twice and the trip records
    cannot say which of the two UTC hours a trip belongs to, so those two hours have no count in
    any zone. Every input that looks back at them is then missing for all 262 zones together:
    y_lag_1 in the next hour, y_lag_24 a day later, y_lag_168 a week later, and so on. No training
    period before November contains that pattern, so the trees have no learned branch for it and
    `hist` sends the rows down the large-value side of every split on those columns.

    For each numeric input, a value that is missing in every zone at that hour is replaced by the
    same zone's value of that input at the most recent hour where it was not missing everywhere
    (it may itself be NaN, e.g. a zone without trips has no duration). Only older values are
    used, so the forecast cutoff is respected. Values missing in only some zones are untouched,
    and the two difference columns are recomputed from their filled parts.

    `df` is a whole feature table (all zones and hours) and is changed in place. Returns it with
    the number of values that went from missing to filled, per column.
    """
    numeric = [c for c in df.columns if c not in NOT_FEATURES and c not in CATEGORICAL
               and df[c].dtype.kind == "f"]
    hour = df["hour_utc"].astype("int64").to_numpy()  # tz-aware timestamps would become slow objects
    codes = pd.factorize(hour)[0]
    rows_per_hour = np.bincount(codes)
    order = np.lexsort((hour, df["zone_id"].to_numpy()))  # zone by zone, in time order
    zone = df["zone_id"].to_numpy()[order]
    first = np.r_[True, zone[1:] != zone[:-1]]
    position = np.arange(len(df))
    gaps, replaced = {}, {}
    for column in numeric:
        values = df[column].to_numpy()
        missing = np.isnan(values)
        gap = (np.bincount(codes, weights=missing, minlength=len(rows_per_hour)) == rows_per_hour)[codes]
        if not gap.any():
            continue
        gaps[column] = gap
        if column in DERIVED:
            continue
        # Row to copy from: the latest row of the same zone that is not part of a gap. A zone's
        # first row always counts as one, so the start of the history is never filled from another zone.
        source = np.maximum.accumulate(np.where(gap[order] & ~first, -1, position))
        filled = np.empty_like(values)
        filled[order] = values[order][source]
        df[column] = filled
        replaced[column] = int((missing & ~np.isnan(filled)).sum())
    for column, (a, b) in DERIVED.items():
        if column in gaps:
            gap, values = gaps[column], df[column].to_numpy().copy()
            values[gap] = df[a].to_numpy()[gap] - df[b].to_numpy()[gap]
            df[column] = values
            replaced[column] = int((gap & ~np.isnan(values)).sum())
    return df, {c: n for c, n in replaced.items() if n}


def load(target, gap_fill=True):
    """Shared feature table of one target; rows without an observed target cannot be trained on or scored."""
    df = pd.read_parquet(PROCESSED / f"features_{VERSION}_{target}.parquet")
    if gap_fill:
        df, _ = carry_over_gaps(df)
    return df[df["actual"].notna()].reset_index(drop=True)


def feature_columns(columns, target, other_service=True, weather=True, month=False):
    """Model inputs, in table order."""
    cols = [c for c in columns if c not in NOT_FEATURES and (month or c != MONTH)]
    if target != "pickups":
        # Drop-offs and trip durations in v1 mix all services, so they cannot be attributed to one
        # service; they are left out of both single-service settings (project plan, step 4.2).
        cols = [c for c in cols if not c.startswith(("dropoffs_", "duration_"))]
    if not other_service:
        cols = [c for c in cols if not c.startswith("other_")]
    if not weather:
        cols = [c for c in cols if not c.startswith("wx_")]
    return cols


class CategoryEncoder:
    """Category lists for zone_id and borough, learned from the training rows only.

    Training and prediction frames are cast to the same sorted category list, so a value always
    maps to the same code. A value that was not in the training rows becomes missing, and XGBoost
    sends it down each split's default branch like any other missing value.
    """

    def fit(self, frame):
        self.categories_ = {c: sorted(frame[c].dropna().unique().tolist()) for c in CATEGORICAL if c in frame}
        return self

    def transform(self, frame):
        out = frame.copy()
        for column, categories in self.categories_.items():
            codes = pd.Index(categories).get_indexer(frame[column])  # -1 where the value was not in training
            out[column] = pd.Categorical.from_codes(codes, categories=categories)
        return out


def make_model(params, n_estimators, seed=SEED, threads=THREADS):
    return xgboost.XGBRegressor(objective="reg:squarederror", tree_method="hist", enable_categorical=True,
                                n_estimators=int(n_estimators), random_state=seed, n_jobs=threads, **params)


def fit_split(df, features, train, test, config, checkpoints=()):
    """Fit on the training rows only, then predict the test rows on the log scale.

    `checkpoints` are smaller tree counts: predictions from the first k trees are exactly what a
    model stopped after k rounds would give, so one fit yields the whole trees-versus-error curve.
    Times include the categorical encoding, as the linear models' times include their preprocessing.
    """
    t0 = time.perf_counter()
    encoder = CategoryEncoder().fit(df.iloc[train])
    X_train = encoder.transform(df.iloc[train][features])
    model = make_model(config["params"], config["n_estimators"], config["seed"], config["threads"])
    model.fit(X_train, df["y"].to_numpy()[train], verbose=False)
    fit_seconds = time.perf_counter() - t0
    del X_train
    t0 = time.perf_counter()
    X_test = encoder.transform(df.iloc[test][features])
    pred = model.predict(X_test).astype(np.float64)
    predict_seconds = time.perf_counter() - t0
    at = {int(k): model.predict(X_test, iteration_range=(0, int(k))).astype(np.float64) for k in checkpoints}
    return {"model": model, "encoder": encoder, "pred": pred, "at": at,
            "fit_seconds": fit_seconds, "predict_seconds": predict_seconds}


# ------------------------------------------------------------------ checks
def check_split(df, train, test, fold):
    """Split facts, raising if the split is not what AGENTS.md describes."""
    start, end = evaluate.data.FOLDS[fold]
    local = df["hour_utc"].dt.tz_convert("America/New_York").dt.tz_localize(None)
    tr, te = local.iloc[train], local.iloc[test]
    if not (tr.min() >= pd.Timestamp("2023-01-01") and tr.max() < pd.Timestamp(start)):
        raise ValueError(f"fold {fold}: training rows outside 2023-01-01..{start}")
    if not (te.min() >= pd.Timestamp(start) and te.max() < pd.Timestamp(end)):
        raise ValueError(f"fold {fold}: evaluation rows outside {start}..{end}")
    # All zones of one hour must be on the same side: label rows 1 (train) / 2 (test) / 0 (unused).
    side = np.zeros(len(df), dtype=np.int8)
    side[train], side[test] = 1, 2
    if pd.Series(side).groupby(df["hour_utc"].to_numpy()).nunique().max() != 1:
        raise ValueError(f"fold {fold}: an hour is split between training and evaluation rows")
    if df["hour_utc"].iloc[train].max() >= df["hour_utc"].iloc[test].min():
        raise ValueError(f"fold {fold}: training hours overlap the evaluation period")
    zones = df["zone_id"].iloc[test].groupby(df["hour_utc"].iloc[test].to_numpy()).nunique()
    return {"fold": fold, "n_train": len(train), "n_pred": len(test),
            "train_first_local": str(tr.min()), "train_last_local": str(tr.max()),
            "pred_first_local": str(te.min()), "pred_last_local": str(te.max()),
            "pred_hours": int(len(zones)), "zones_per_hour_min": int(zones.min()), "zones_per_hour_max": int(zones.max())}


def check_predictions(predictions):
    """No duplicate keys and only finite values."""
    if predictions.duplicated(PREDICTION_KEYS).any():
        raise ValueError("duplicate prediction keys")
    if not np.isfinite(predictions["y_pred_log"]).all():
        raise ValueError("non-finite predictions")


def check_coverage(predictions, actual, history):
    """Prediction rows against the shared evaluation data, before they are scored.

    evaluate.score_prepared trusts its caller for the rows, so this is checked here. Every eligible
    zone-hour of each labelled period must have exactly one prediction and nothing else may be
    predicted (evaluate.align_predictions raises otherwise), and the counts this model's table
    carries for those rows (`actual`, in prediction order) must be the shared ones.
    """
    aligned = evaluate.align_predictions(predictions, history)
    shared = predictions[PREDICTION_KEYS].merge(aligned[PREDICTION_KEYS + ["actual"]], on=PREDICTION_KEYS,
                                                how="left", validate="one_to_one")["actual"]
    if not np.array_equal(shared.to_numpy(dtype=np.float64), np.asarray(actual, dtype=np.float64)):
        raise ValueError("the counts of the prediction rows differ from the shared evaluation data")


def dst_table(df, predictions, year=2023):
    """Predictions around the November fall-back change (01:00 local occurs twice, with no counts).

    Lists the evening before, and every hour whose 1, 2, 3, 24 or 168-hour lag lands on one of
    the two hours without counts.
    """
    day = pd.Timestamp({2023: "2023-11-05", 2024: "2024-11-03"}[year], tz="UTC")
    gaps = [day + pd.Timedelta(hours=h) for h in (5, 6)]
    lags = (1, 2, 3, 24, 168)
    hours = sorted(set(pd.date_range(day + pd.Timedelta(hours=2), day + pd.Timedelta(hours=9), freq="h"))
                   | {g + pd.Timedelta(hours=k) for g in gaps for k in lags})
    pred = predictions[predictions["hour_utc"].isin(hours)]
    merged = pred.merge(df[["hour_utc", "zone_id", "actual"]], on=["hour_utc", "zone_id"], how="left")
    merged["predicted"] = np.maximum(np.expm1(merged["y_pred_log"]), 0)
    merged["sq"] = (merged["predicted"] - merged["actual"]) ** 2
    table = merged.groupby("hour_utc").agg(prediction_rows=("zone_id", "size"), mean_actual=("actual", "mean"),
                                           mean_predicted=("predicted", "mean"), max_predicted=("predicted", "max"),
                                           rmse=("sq", lambda s: float(np.sqrt(s.mean()))))
    table = table.reindex(pd.DatetimeIndex(hours, name="hour_utc"))
    table.insert(0, "hour_local", table.index.tz_convert("America/New_York").strftime("%Y-%m-%d %H:%M %Z"))
    table.insert(1, "lags_on_repeated_hour", [" ".join(str(k) for k in lags if h - pd.Timedelta(hours=k) in gaps)
                                              for h in table.index])
    table["prediction_rows"] = table["prediction_rows"].fillna(0).astype(int)
    return table.reset_index()


# ------------------------------------------------------------------ scoring
def eval_history(target):
    """Shared evaluation rows of one target (score() is several times faster than on all three)."""
    data = pd.read_parquet(evaluate.data.DEFAULT_DATA, filters=[("target", "==", target)])
    return evaluate.load_data(data)


def prepare(df, train, test, fold, history):
    """One split's reference values for the shared evaluator, computed once and reused.

    The weekly baseline of the evaluation rows is looked up in `history` (which reaches back to
    December 2022). The MASE denominator and the demand and busy thresholds come from the rows
    passed as `train`, so `train` has to be the split's whole training period.
    """
    return evaluate.prepare_fold(df.iloc[train][SHARED], df.iloc[test][SHARED], fold, history=history)


def write_metrics(path, tables):
    """Aggregate scores and every diagnostic table of a final evaluation in one JSON report.

    Same layout as reports/linear/*/test_metrics_*.json. The row-level table is left out:
    predictions are saved separately as parquet.
    """
    report = {key: json.loads(table.to_json(orient="records", date_format="iso", double_precision=15))
              for key, table in tables.items() if key != "rows"}
    Path(path).write_text(json.dumps(report, indent=2) + "\n")


def final_scores_file(folder, suffix=""):
    """Where a final evaluation's scores are stored in `folder`, or None.

    The JSON metrics report (test_metrics<suffix>.json) if there is one, otherwise the per-table
    CSV (test_scores<suffix>.csv) written by runs made before the team adopted the JSON report.
    """
    for path in (Path(folder) / f"test_metrics{suffix}.json", Path(folder) / f"test_scores{suffix}.csv"):
        if path.exists():
            return path
    return None


def final_tables(folder, suffix=""):
    """Tables of the final evaluation stored in `folder`, keyed like the evaluator's result."""
    path = final_scores_file(folder, suffix)
    if path is None:
        raise FileNotFoundError(f"no final-evaluation tables test_*{suffix}.* in {folder}")
    if path.suffix == ".json":
        return {key: pd.DataFrame(rows) for key, rows in json.loads(path.read_text()).items()}
    files = {key: Path(folder) / f"test_{key}{suffix}.csv" for key in ("scores", *DIAGNOSTICS)}
    return {key: pd.read_csv(file) for key, file in files.items() if file.exists()}


def squared_error_sum(actual, pred_log):
    """Sum of squared pickup-count errors with the evaluator's transform: max(expm1(pred), 0)."""
    with np.errstate(over="ignore"):
        pred = np.maximum(np.expm1(np.asarray(pred_log, dtype=np.float64)), 0)
    return float(np.sum((pred - np.asarray(actual, dtype=np.float64)) ** 2))


def summary_row(name, scores):
    """One line per model from the evaluator's `scores` table."""
    own = scores[(scores.population == "all") & (scores.model == "model")].set_index("fold")
    row = {"model": name, **{f"rmse_fold_{f}": own.loc[f, "rmse"] for f in own.index if f not in ("pooled", "test")}}
    for key in ("pooled", "test"):
        if key not in own.index:
            continue
        p = own.loc[key]
        common = scores[(scores.population == "common") & (scores.fold == key)].set_index("model")
        row.update({f"{key}_rmse": p.rmse, f"{key}_mae": p.mae, f"{key}_log_rmse": p.log_rmse,
                    f"{key}_log_mae": p.log_mae, f"{key}_mase": p.mase, "n": int(p.n),
                    "common_n": int(common.loc["model", "n"]), "common_excluded": int(common.loc["model", "excluded"]),
                    "common_rmse": common.loc["model", "rmse"], "common_mae": common.loc["model", "mae"],
                    "weekly_common_rmse": common.loc["weekly", "rmse"], "weekly_common_mae": common.loc["weekly", "mae"]})
    return row


def upsert(path, row, key="model"):
    """Add or replace one row of a small results table."""
    table = pd.DataFrame([row])
    if path.exists():
        old = pd.read_csv(path)
        table = pd.concat([old[old[key] != row[key]], table], ignore_index=True)
    sort = next((c for c in ("pooled_rmse", "test_rmse") if c in table.columns), None)
    if sort:
        table = table.sort_values(sort, ignore_index=True)
    table.to_csv(path, index=False)
    return table


# ------------------------------------------------------------------ run records
def peak_rss_mb():
    """Process-wide peak resident memory; ru_maxrss is bytes on macOS but KiB on Linux."""
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return round(peak / (2**20 if sys.platform == "darwin" else 2**10), 1)


def environment():
    """Versions and hardware, stored next to every result."""
    def sysctl(key):
        try:
            return subprocess.run(["sysctl", "-n", key], capture_output=True, text=True, timeout=5).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            return ""

    info = {"python": platform.python_version(), "platform": platform.platform(), "machine": platform.machine(),
            "cpu_count": os.cpu_count(), "xgboost": xgboost.__version__, "pandas": pd.__version__,
            "numpy": np.__version__}
    if sys.platform == "darwin":
        info.update(cpu=sysctl("machdep.cpu.brand_string"), ram_gb=round(int(sysctl("hw.memsize") or 0) / 2**30),
                    rosetta_translated=sysctl("sysctl.proc_translated") == "1")
    return info


def read_config(path=None, name=None, trees=None, seed=None, threads=None):
    """Model settings: the library defaults, or a JSON file with params / n_estimators / seed / threads."""
    config = {"name": "default", "params": dict(DEFAULT_PARAMS), "n_estimators": DEFAULT_TREES,
              "seed": SEED, "threads": THREADS}
    if path:
        stored = json.loads(Path(path).read_text())
        unknown = set(stored["params"]) - set(DEFAULT_PARAMS)
        if unknown:
            raise ValueError(f"unknown parameters in {path}: {sorted(unknown)}")
        config.update(name=stored.get("name", Path(path).stem), n_estimators=stored["n_estimators"],
                      seed=stored.get("seed", SEED), threads=stored.get("threads", THREADS))
        config["params"].update(stored["params"])
    for key, value in (("name", name), ("n_estimators", trees), ("seed", seed), ("threads", threads)):
        if value is not None:
            config[key] = value
    return config


def out_dir(args):
    suffix = ("" if args.other_service else "_no_other") + ("" if args.weather else "_no_wx") + \
             ("_with_month" if args.month else "") + ("" if args.gap_fill else "_native_na")
    out = REPORTS / f"{args.target}{suffix}"
    out.mkdir(parents=True, exist_ok=True)
    return out


def write_settings(path, args, config, features, extra=None):
    record = {"target": args.target, "feature_version": VERSION, "config": config,
              "other_service": args.other_service, "weather": args.weather, "month": args.month,
              "gap_fill": args.gap_fill,
              "n_features": len(features), "features": features, "categorical": CATEGORICAL,
              "environment": environment(), **(extra or {})}
    path.write_text(json.dumps(record, indent=2) + "\n")


# ------------------------------------------------------------------ commands
def smoke(args):
    """Fit -> predict -> score on fold 1 only. Prints checks; writes nothing, so it is never a result."""
    df = load(args.target, args.gap_fill)
    features = feature_columns(df.columns, args.target, args.other_service, args.weather, args.month)
    config = read_config(args.config, args.name, args.trees, args.seed, args.threads)
    print(f"SMOKE TEST (not an experiment): target={args.target}, rows with a target: {len(df):,}")
    print(f"{len(features)} features: {features}")
    print("dtypes:", {c: str(df[c].dtype) for c in CATEGORICAL + ['hour_utc', 'actual', 'y']})
    fold, train, test = next(iter(evaluate.validation_splits(df)))
    print("split:", check_split(df, train, test, fold))
    result = fit_split(df, features, train, test, config, checkpoints=[max(1, config["n_estimators"] // 2)])
    booster = result["model"].get_booster()
    learner = json.loads(booster.save_config())["learner"]
    tree = learner["gradient_booster"]["tree_train_param"]
    print("trees:", booster.num_boosted_rounds(), "| effective settings:",
          {k: tree[k] for k in ("learning_rate", "max_depth", "min_child_weight", "subsample",
                                "colsample_bytree", "reg_alpha", "reg_lambda", "max_cat_to_onehot", "max_bin")
           if k in tree})
    print("feature types:", dict(zip(booster.feature_names, booster.feature_types)))
    batch = evaluate.prediction_batch(df.iloc[test], result["pred"], fold)
    check_predictions(batch)
    history = eval_history(args.target)
    check_coverage(batch, df["actual"].to_numpy()[test], history)
    scores = evaluate.score_prepared([prepare(df, train, test, fold, history)], [result["pred"]], mode="full")["scores"]
    print(scores.round(4).to_string(index=False))
    official = scores[(scores.population == "all") & (scores.model == "model")].iloc[0]
    fast = np.sqrt(squared_error_sum(df["actual"].to_numpy()[test], result["pred"]) / len(test))
    print(f"fast count RMSE {fast:.10f} vs evaluator {official.rmse:.10f} (difference {abs(fast - official.rmse):.2e})")
    # The evaluator's older entry point matches predictions to the shared rows by key; same numbers expected.
    by_key = evaluate.score(batch, data=history)["scores"]
    numeric = scores.select_dtypes("number").columns
    gap = (scores[numeric] - by_key[numeric]).abs().to_numpy()
    print(f"prepared scoring vs key-matched evaluate.score: largest difference {np.nanmax(gap):.2e}")
    print(f"fit {result['fit_seconds']:.1f}s, predict {result['predict_seconds']:.2f}s, peak RSS {peak_rss_mb():.0f} MB")


def cross_validate(args):
    df = load(args.target, args.gap_fill)
    features = feature_columns(df.columns, args.target, args.other_service, args.weather, args.month)
    config = read_config(args.config, args.name, args.trees, args.seed, args.threads)
    out, name = out_dir(args), config["name"]
    print(f"{args.target}: {len(features)} features, config {config}", flush=True)
    history = eval_history(args.target)
    batches, prepared, actual, runs, sse, checks = [], [], [], [], 0.0, []
    for fold, train, test in evaluate.validation_splits(df):
        checks.append(check_split(df, train, test, fold))
        result = fit_split(df, features, train, test, config)
        batches.append(evaluate.prediction_batch(df.iloc[test], result["pred"], fold))
        prepared.append(prepare(df, train, test, fold, history))
        actual.append(df["actual"].to_numpy()[test])
        sse += squared_error_sum(df["actual"].to_numpy()[test], result["pred"])
        runs.append({"target": args.target, "fold": fold, "model": name, "n_train": len(train), "n_pred": len(test),
                     "n_features": len(features), "n_estimators": config["n_estimators"],
                     "fit_seconds": round(result["fit_seconds"], 2),
                     "predict_seconds": round(result["predict_seconds"], 3), "peak_rss_mb": peak_rss_mb()})
        print(f"  fold {fold}: train {len(train):,}, validate {len(test):,}, fit {result['fit_seconds']:.1f}s", flush=True)
    predictions = pd.concat(batches, ignore_index=True)
    check_predictions(predictions)
    (out / "cv_predictions").mkdir(exist_ok=True)
    predictions.to_parquet(out / "cv_predictions" / f"{name}.parquet", index=False)  # before scoring
    check_coverage(predictions, np.concatenate(actual), history)
    # Batches are in splitter order, the order of the prepared folds.
    tables = evaluate.score_prepared(prepared, [batch["y_pred_log"].to_numpy() for batch in batches], mode="full")
    scores = tables["scores"]
    scores.to_csv(out / f"cv_eval_{name}.csv", index=False)
    for key in DIAGNOSTICS:
        tables[key].to_csv(out / f"cv_{key}_{name}.csv", index=False)
    dst_table(df, predictions, 2023).to_csv(out / f"cv_dst_{name}.csv", index=False)
    runs = pd.DataFrame(runs)
    old = pd.read_csv(out / "cv_runs.csv", dtype={"fold": str}) if (out / "cv_runs.csv").exists() else None
    pd.concat([old[old.model != name], runs] if old is not None else [runs], ignore_index=True).to_csv(
        out / "cv_runs.csv", index=False)
    row = summary_row(name, scores)
    fast = float(np.sqrt(sse / len(predictions)))
    row.update(n_estimators=config["n_estimators"], **config["params"], seed=config["seed"],
               fit_seconds=runs.fit_seconds.mean(), predict_seconds=runs.predict_seconds.mean())
    table = upsert(out / "cv_scores.csv", row)
    write_settings(out / f"settings_{name}.json", args, config, features,
                   {"splits": checks, "fast_rmse_minus_evaluator": fast - row["pooled_rmse"]})
    if abs(fast - row["pooled_rmse"]) > 1e-9 * row["pooled_rmse"]:
        raise ValueError(f"fast pooled RMSE {fast} does not match the evaluator's {row['pooled_rmse']}")
    print(scores[scores.fold == "pooled"].round(4).to_string(index=False))
    print(table[["model", "pooled_rmse", "pooled_mae", "pooled_log_rmse", "pooled_mase"]].round(4).to_string(index=False))
    return row


def final_test(args):
    """Refit the locked settings on all of 2023 and score all of 2024.

    The scores and every diagnostic table go to one JSON report (test_metrics.json); the
    predictions are saved separately, before anything is scored.
    """
    if args.target == "pickups" and not args.config:
        args.config = str(LOCKED)
    if not args.config or not Path(args.config).exists():
        raise SystemExit("final-test needs the locked config (reports/xgboost/pickups/locked_config.json)")
    df = load(args.target, args.gap_fill)
    features = feature_columns(df.columns, args.target, args.other_service, args.weather, args.month)
    config = read_config(args.config, args.name, args.trees, args.seed, args.threads)
    locked = json.loads(Path(args.config).read_text())
    if "features" in locked and locked["features"] != features:
        raise SystemExit("feature list differs from the locked config; refusing to run the final test")
    if args.gap_fill != locked.get("gap_fill", True) and "native_missing" not in locked.get("declared_ablations", []):
        raise SystemExit("this missing-value handling is neither the locked one nor a declared ablation")
    out = out_dir(args)
    fold, train, test = evaluate.final_test_split(df)
    check = check_split(df, train, test, fold)
    result = fit_split(df, features, train, test, config)
    pred = evaluate.prediction_batch(df.iloc[test], result["pred"], fold)
    check_predictions(pred)
    pred.to_parquet(out / "test_predictions.parquet", index=False)  # saved before scoring
    eval_data = eval_history(args.target)
    check_coverage(pred, df["actual"].to_numpy()[test], eval_data)
    tables = evaluate.score_prepared([prepare(df, train, test, fold, eval_data)], [pred["y_pred_log"].to_numpy()],
                                     mode="full")
    write_metrics(out / "test_metrics.json", tables)
    dst_table(df, pred, 2024).to_csv(out / "test_dst.csv", index=False)
    run = {"target": args.target, "fold": fold, "model": config["name"], "n_train": len(train), "n_pred": len(test),
           "n_features": len(features), "n_estimators": config["n_estimators"],
           "fit_seconds": round(result["fit_seconds"], 2), "predict_seconds": round(result["predict_seconds"], 3),
           "peak_rss_mb": peak_rss_mb()}
    pd.DataFrame([run]).to_csv(out / "test_run.csv", index=False)
    booster = result["model"].get_booster()
    gain = pd.Series(booster.get_score(importance_type="total_gain"), name="total_gain")
    (gain / gain.sum()).rename("share_of_total_gain").sort_values(ascending=False).rename_axis("feature").to_csv(
        out / "test_feature_gain.csv")
    import matplotlib
    matplotlib.use("Agg")
    fig, _ = evaluate.plot_day(pred, day=args.plot_day, target=args.target, fold="test", zones=PLOT_ZONES,
                               data=eval_data)
    fig.savefig(out / "test_day.png", dpi=150)
    write_settings(out / "settings_test.json", args, config, features,
                   {"split": check, "plot_day": args.plot_day, "plot_zones": PLOT_ZONES})
    print(tables["scores"].round(4).to_string(index=False))


def add_run_options(p):
    p.add_argument("--target", default="pickups", choices=TARGETS)
    p.add_argument("--config", help="JSON file with params / n_estimators / seed / threads (default: XGBoost defaults)")
    p.add_argument("--name", help="label for the output files (default: the config's name)")
    p.add_argument("--trees", type=int, help="override n_estimators")
    p.add_argument("--seed", type=int)
    p.add_argument("--threads", type=int)
    p.add_argument("--no-other-service", dest="other_service", action="store_false",
                   help="drop the other service's past pickups (other_*)")
    p.add_argument("--no-weather", dest="weather", action="store_false", help="drop the wx_* columns")
    p.add_argument("--with-month", dest="month", action="store_true", help="keep the month column (ablation)")
    p.add_argument("--native-missing", dest="gap_fill", action="store_false",
                   help="leave lags on the repeated clock-change hour as NaN (ablation)")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = p.add_subparsers(dest="command", required=True)
    for name, help_text in (("smoke", "one-fold check, prints only"), ("cv", "five-fold cross-validation"),
                            ("final-test", "refit on 2023 and score 2024")):
        add_run_options(commands.add_parser(name, help=help_text))
    commands.choices["final-test"].add_argument("--plot-day", default=PLOT_DAY)
    args = p.parse_args(argv)
    {"smoke": smoke, "cv": cross_validate, "final-test": final_test}[args.command](args)


if __name__ == "__main__":
    main()
