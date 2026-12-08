"""Extra analyses for the linear models (combined pickups).

Run from the repository root:

    python -m src.models.linear_extras historical-mean   # reference model, 5 folds + 2024 test
    python -m src.models.linear_extras lasso-path        # which features Lasso drops first
    python -m src.models.linear_extras learning-curve    # accuracy and cost vs training size

Outputs go to reports/linear/pickups/.
"""
import argparse
import time
import tracemalloc
from pathlib import Path

import numpy as np
import pandas as pd

from src import evaluate
from src.models.linear import GramLasso, ROOT, load, preprocessor

OUT = ROOT / "reports/linear/pickups"
TARGET = "pickups"


def eval_rows():
    """Load observed evaluation and history rows for the combined target."""
    data = evaluate.load_data()
    return data[(data.target == TARGET) & data.actual.notna()].reset_index(drop=True)


def pooled(scores, fold="pooled"):
    """Select the model's all-row metrics for a fold or pooled validation."""
    s = scores[(scores.population == "all") & (scores.model == "model") & (scores.fold == fold)].iloc[0]
    return s


# ---------------------------------------------------------------- historical mean
def historical_mean():
    """Fit the historical mean on each split and save its validation/test scores."""
    data = eval_rows()
    prepared, predictions = [], []
    for fold, tr, va in evaluate.validation_splits(data):
        train, validation = data.iloc[tr], data.iloc[va]
        batch = evaluate.historical_mean(train, validation, fold)
        prepared.append(evaluate.prepare_fold(train, validation, fold, history=data))
        predictions.append(batch.y_pred_log.to_numpy())
    fold, tr, te = evaluate.final_test_split(data)
    test = evaluate.historical_mean(data.iloc[tr], data.iloc[te], fold)
    test_prepared = evaluate.prepare_fold(data.iloc[tr], data.iloc[te], fold, history=data)
    rows = []
    for name, folds, values, f in [("cv", prepared, predictions, "pooled"),
                                   ("test", [test_prepared], [test.y_pred_log.to_numpy()], "test")]:
        s = pooled(evaluate.score_prepared(folds, values, mode="quick")["scores"], f)
        rows.append(dict(split=name, rmse=s.rmse, mae=s.mae, mase=s.mase, log_rmse=s.log_rmse, n=s.n))
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "historical_mean_scores.csv", index=False)
    print(table.round(4).to_string(index=False))


# ---------------------------------------------------------------- lasso path
GROUPS = [("zone", "cat__zone_id_"), ("borough", "cat__borough_"), ("hour of week", "cat__hour_of_week_"),
          ("own lags", "num__y_lag_"), ("own rolling / trend", "num__y_"), ("adjacent zones", "num__nbr_"),
          ("borough / city totals", "num__borough_others"), ("borough / city totals", "num__city_"),
          ("drop-offs", "num__dropoffs_"), ("trip duration", "num__duration_"), ("weather", "num__wx_"),
          ("calendar flags", "num__is_")]


def group_of(name):
    return next(g for g, prefix in GROUPS if name.startswith(prefix))


def lasso_path(alpha=1e-4):
    df, numeric = load(TARGET)
    *_, (fold, train, _) = evaluate.validation_splits(df)  # fold 5 training period: Jan-Oct 2023
    prep = preprocessor(numeric)
    X = prep.fit_transform(df.iloc[train])
    names = prep.get_feature_names_out()
    stats = GramLasso.stats(X, df["y"].to_numpy()[train])
    alphas = np.logspace(-6, -1, 41)
    coefs = np.array([GramLasso(a).fit(X, None, stats=stats).coef_ for a in alphas])
    nonzero = np.abs(coefs) > 1e-10
    # Largest alpha at which each feature is still in the model (features are dropped as alpha grows).
    last = np.array([alphas[np.flatnonzero(col)].max() if col.any() else np.nan for col in nonzero.T])
    best = coefs[np.argmin(np.abs(alphas - alpha))]
    features = pd.DataFrame({"feature": names, "group": [group_of(n) for n in names],
                             "last_alpha_nonzero": last, "coef_at_chosen_alpha": best})
    features = features.sort_values(["last_alpha_nonzero", "feature"], ascending=[False, True])
    features.to_csv(OUT / "lasso_path_features.csv", index=False)
    counts = pd.DataFrame(nonzero, columns=names).T.groupby([group_of(n) for n in names]).sum().T
    counts.insert(0, "alpha", alphas)
    counts.to_csv(OUT / "lasso_path_group_counts.csv", index=False)
    plot_path(counts, features, alpha)
    sizes = features.groupby("group").size()
    summary = features.groupby("group").last_alpha_nonzero.agg(["median", "max"])
    summary["n_features"] = sizes
    summary["kept_at_chosen_alpha"] = features.groupby("group")["coef_at_chosen_alpha"].apply(lambda c: int((c.abs() > 1e-10).sum()))
    print(summary.sort_values("max").to_string())
    print("\nLast 15 features to survive:")
    print(features.head(15)[["feature", "last_alpha_nonzero", "coef_at_chosen_alpha"]].round(4).to_string(index=False))


def plot_path(counts, features, alpha=1e-4):
    """One row per feature group: alpha where half the group is gone, and where its last feature goes."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    stats = features.groupby("group").last_alpha_nonzero.agg(half="median", last="max", n="size")
    stats = stats.sort_values(["last", "half"])
    y = np.arange(len(stats))
    fig, ax = plt.subplots(figsize=(8, 4.6))
    ax.hlines(y, stats.half, stats["last"], color="#b0b0b0", lw=3)
    ax.plot(stats.half, y, "o", color="#9a9a9a", label="half of the group removed")
    ax.plot(stats["last"], y, "o", color="#1f77b4", label="last feature of the group removed")
    ax.axvline(alpha, color="gray", ls="--", lw=1)
    ax.text(alpha * 0.9, len(stats) - 1.5, f"chosen α = {alpha:g}", fontsize=8, color="gray", ha="right")
    ax.set_yticks(y, [f"{g} ({n})" for g, n in zip(stats.index, stats.n)])
    ax.set_xscale("log")
    ax.set_xlim(5e-7, 0.2)
    ax.set_xlabel("Lasso penalty α (log scale); groups that drop out earlier sit lower")
    ax.set_title("Zone dummies go first; own-zone lags survive every penalty tested\n"
                 "(fold 5 training, Jan–Oct 2023; number of features in brackets)", fontsize=10)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2, fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "lasso_path_groups.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- learning curve
def learning_curve(months=(1, 3, 6, 10), alpha=1e-4):
    """Compare shorter model training windows using one full-fold MASE reference."""
    df, numeric = load(TARGET)
    data = eval_rows()
    *_, (fold, _, val) = evaluate.validation_splits(df)  # validate on November 2023 (fold 5)
    *_, (_, reference_train, _) = evaluate.validation_splits(data)
    # Preserve the legacy MASE denominator: Jan–Oct shared data, not each shorter model window.
    prepared = evaluate.prepare_fold(data.iloc[reference_train], df.iloc[val], fold, history=data)
    local = df.hour_utc.dt.tz_convert("America/New_York").dt.tz_localize(None)
    end = pd.Timestamp("2023-11-01")
    rows = []
    for m in months:
        start = end - pd.DateOffset(months=m)
        train = np.flatnonzero(((local >= start) & (local < end)).to_numpy())
        for name, model in [(f"lasso_{alpha:g}", GramLasso(alpha)), ("linear", GramLasso(0.0))]:
            tracemalloc.start()
            t0 = time.perf_counter()
            prep = preprocessor(numeric)
            X = prep.fit_transform(df.iloc[train])
            model.fit(X, df["y"].to_numpy()[train])
            fit_s = time.perf_counter() - t0
            _, fit_peak = tracemalloc.get_traced_memory()
            tracemalloc.reset_peak()
            t0 = time.perf_counter()
            pred = model.predict(prep.transform(df.iloc[val]))
            pred_s = time.perf_counter() - t0
            _, pred_peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            s = pooled(evaluate.score_prepared([prepared], [pred], mode="quick")["scores"], fold)
            rows.append(dict(model=name, train_months=m, train_start=start.date(), n_train=len(train),
                             n_val=len(val), rmse=s.rmse, mae=s.mae, log_rmse=s.log_rmse,
                             fit_seconds=round(fit_s, 2), predict_seconds=round(pred_s, 2),
                             fit_peak_mb=round(fit_peak / 2**20, 1), predict_peak_mb=round(pred_peak / 2**20, 1),
                             nonzero_coef=int((np.abs(model.coef_) > 1e-10).sum())))
            print(rows[-1], flush=True)
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "learning_curve.csv", index=False)
    plot_learning(table)


def plot_learning(table):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    for name, g in table.groupby("model"):
        label = f"Lasso α = {name.removeprefix('lasso_')}" if name.startswith("lasso") else "Linear regression"
        axes[0].plot(g.train_months, g.rmse, "o-", label=label)
        axes[1].plot(g.train_months, g.fit_seconds, "o-", label=label)
        axes[2].plot(g.train_months, g.fit_peak_mb, "o-", label=label)
    for ax, title in zip(axes, ["Validation RMSE, Nov 2023 (pickups)", "Training time (s)", "Peak memory while training (MB)"]):
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("Training months (ending 31 Oct 2023)")
        ax.set_xticks(sorted(table.train_months.unique()))
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "learning_curve.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("analysis", choices=["historical-mean", "lasso-path", "learning-curve"])
    p.add_argument("--alpha", type=float, default=1e-4, help="chosen Lasso alpha (from CV)")
    args = p.parse_args()
    if args.analysis == "historical-mean":
        historical_mean()
    elif args.analysis == "lasso-path":
        lasso_path(args.alpha)
    else:
        learning_curve(alpha=args.alpha)


if __name__ == "__main__":
    main()
