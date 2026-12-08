"""Models 2 and 3: linear regression and Lasso on the shared v1 features.

Run from the repository root:

    python -m src.models.linear                         # 5-fold CV, combined pickups
    python -m src.models.linear --target pickups_yellow
    python -m src.models.linear --final-test --alpha 1e-4

Every learned step (imputation, scaling, one-hot categories) is fitted on each
fold's training period only. Predictions are on the log1p scale and are scored
with the shared src.evaluate package. Outputs go to reports/linear/<target>/.
"""
import argparse
import json
import resource
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, OneToOneFeatureMixin, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Lasso
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src import evaluate
from src.features.build_features import CATEGORICAL, PROCESSED, VERSION

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ALPHAS = (1e-6, 1e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1)
NOT_FEATURES = {"hour_utc", "target", "actual", "y", "feature_version",
                "hour", "dow",  # covered by the hour_of_week one-hot
                # Exact differences of lags on the log scale (lag_1 - lag_2, lag_1 - roll_24): they add
                # nothing to a linear model, and when imputation breaks the identity (the DST fall-back
                # hour) the near-collinear directions blow up the least-squares forecast. Trees keep them.
                "y_momentum", "y_ratio_1_24"}
# Month is left out: under expanding-window CV the validation month never occurs
# in training, so its one-hot column would be unseen. lag_168/roll_168 carry seasonality.
MODEL_CATEGORICAL = [c for c in CATEGORICAL if c != "month"]


def load(target, drop_other=False):
    df = pd.read_parquet(PROCESSED / f"features_{VERSION}_{target}.parquet")
    # Only rows with an observed target can be trained on or scored.
    df = df[df["actual"].notna()].reset_index(drop=True)
    numeric = [c for c in df.columns if c not in NOT_FEATURES and c not in CATEGORICAL]
    if target != "pickups":
        # Drop-offs and trip durations in the hourly table mix all services, so they cannot be
        # attributed to one service; the project plan excludes them from single-service runs.
        numeric = [c for c in numeric if not c.startswith(("dropoffs_", "duration_"))]
    if drop_other:
        numeric = [c for c in numeric if not c.startswith("other_")]
    return df, numeric


class ClipToTrainRange(OneToOneFeatureMixin, TransformerMixin, BaseEstimator):
    """Clip each column to its training min/max.

    A linear model extrapolates without limit. When a fold's training months
    never saw a condition (e.g. sub-5 °C hours before November), the standardised
    value in validation can be hundreds of standard deviations out and swamp the
    forecast. Clipping keeps inputs within what the model was fitted on.
    """

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        self.min_, self.max_ = np.nanmin(X, axis=0), np.nanmax(X, axis=0)
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X):
        return np.clip(np.asarray(X, dtype=float), self.min_, self.max_)


def preprocessor(numeric):
    return ColumnTransformer(
        [("cat", OneHotEncoder(handle_unknown="ignore", dtype=np.float32), MODEL_CATEGORICAL),
         ("num", make_pipeline(SimpleImputer(strategy="median"), ClipToTrainRange(), StandardScaler()), numeric)],
        sparse_threshold=1.0)  # keep the design matrix sparse to fit in memory


class GramLasso:
    """Lasso with an intercept, solved exactly through the p x p Gram matrix.

    sklearn's Lasso minimises (1/2n)||y - b - Xw||^2 + alpha*||w||_1. After
    centring, the loss depends on the data only through G = Xc'Xc and
    c = Xc'yc. Writing G = L'L (eigendecomposition) and solving L'z = c gives
    ||yc - Xc w||^2 = ||z - L w||^2 + const, so fitting sklearn's Lasso on the
    small (rank x p) problem (L, z) with alpha scaled by n/rank returns the same
    coefficients as fitting on all n rows, in seconds instead of hours.

    alpha=0 gives ordinary least squares (minimum-norm solution). Solving it
    this way in float64 is stable even though the one-hot blocks and features
    such as momentum = lag_1 - lag_2 are exactly collinear.
    """

    def __init__(self, alpha, max_iter=200_000, tol=1e-6):
        self.alpha, self.max_iter, self.tol = alpha, max_iter, tol

    @staticmethod
    def stats(X, y):
        """Gram-matrix summary of (X, y); compute once per fold and share across alphas."""
        X = X.astype(np.float64)
        y = np.asarray(y, dtype=np.float64)
        n = X.shape[0]
        mu = np.asarray(X.mean(axis=0)).ravel()
        y_mean = y.mean()
        gram = X.T @ X
        gram = (gram.toarray() if hasattr(gram, "toarray") else gram) - n * np.outer(mu, mu)
        xy = np.asarray(X.T @ y).ravel() - n * mu * y_mean
        vals, vecs = np.linalg.eigh(gram)
        keep = vals > vals.max() * 1e-12  # one-hot blocks make G singular; drop the null space
        root = np.sqrt(vals[keep])
        L = root[:, None] * vecs[:, keep].T
        z = (vecs[:, keep].T @ xy) / root
        return dict(n=n, mu=mu, y_mean=y_mean, L=L, z=z)

    def fit(self, X, y, stats=None):
        s = stats if stats is not None else self.stats(X, y)
        n, mu, y_mean, L, z = s["n"], s["mu"], s["y_mean"], s["L"], s["z"]
        if self.alpha == 0:
            self.coef_ = np.linalg.lstsq(L, z, rcond=None)[0]
            self.n_iter_ = None
        else:
            # A non-converged fit is an error, never a silently reported result.
            with warnings.catch_warnings():
                warnings.simplefilter("error", ConvergenceWarning)
                self.model_ = Lasso(alpha=self.alpha * n / L.shape[0], fit_intercept=False,
                                    max_iter=self.max_iter, tol=self.tol).fit(L, z)
            self.coef_ = self.model_.coef_
            self.n_iter_ = self.model_.n_iter_
        self.intercept_ = y_mean - mu @ self.coef_
        return self

    def predict(self, X):
        return np.asarray(X @ self.coef_).ravel() + self.intercept_


def peak_rss_mb():
    """Process-wide peak resident memory; ru_maxrss is bytes on macOS but KiB on Linux."""
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return round(peak / (2**20 if sys.platform == "darwin" else 2**10), 1)


def make_models(alphas):
    """Model name -> alpha; alpha 0 is ordinary least squares."""
    return {"linear": 0.0, **{f"lasso_{a:g}": a for a in alphas}}


def run_split(df, numeric, train, test, fold, target, models, log):
    """Fit preprocessing on the training rows, then every model on one shared Gram matrix."""
    prep = preprocessor(numeric)
    X_train = prep.fit_transform(df.iloc[train])
    X_test = prep.transform(df.iloc[test])
    y_train = df["y"].to_numpy()[train]
    names = prep.get_feature_names_out()
    t0 = time.perf_counter()
    gram_stats = GramLasso.stats(X_train, y_train)
    gram_s = time.perf_counter() - t0
    print(f"  fold {fold}  Gram matrix: {gram_s:.1f}s (shared by all alphas)", flush=True)
    batches, fitted = {}, {}
    for name, alpha in models.items():
        model = GramLasso(alpha)
        t0 = time.perf_counter()
        model.fit(X_train, y_train, stats=gram_stats)
        fit_s = time.perf_counter() - t0
        t0 = time.perf_counter()
        pred = model.predict(X_test)
        pred_s = time.perf_counter() - t0
        batches[name] = evaluate.prediction_batch(df.iloc[test], pred, fold)
        fitted[name] = model
        log.append(dict(target=target, fold=fold, model=name, alpha=alpha,
                        n_train=len(train), n_pred=len(test), n_features=X_train.shape[1],
                        nonzero_coef=int(np.sum(np.abs(model.coef_) > 1e-12)),
                        fit_seconds=round(fit_s, 2), gram_seconds=round(gram_s, 2), predict_seconds=round(pred_s, 3),
                        n_iter=model.n_iter_,
                        peak_rss_mb=peak_rss_mb()))  # process-wide; linear_extras measures per fit
        print(f"  fold {fold} {name:>14}: fit {fit_s:6.1f}s, nonzero {log[-1]['nonzero_coef']}/{X_train.shape[1]}", flush=True)
    return batches, fitted, names


def summarize(predictions, prepared):
    """Score every candidate against the same precomputed validation folds."""
    rows = []
    for name, pred in predictions.items():
        print(f"scoring {name}", flush=True)
        # Batches are kept in splitter order, matching the corresponding prepared fold.
        scores = evaluate.score_prepared(prepared, [batch.y_pred_log.to_numpy() for batch in pred], mode="quick")["scores"]
        s = scores[(scores.population == "all") & (scores.model == "model")].set_index("fold")
        row = {"model": name, **{f"rmse_fold_{f}": s.loc[f, "rmse"] for f in s.index if f != "pooled"}}
        if "pooled" in s.index:
            row.update(pooled_rmse=s.loc["pooled", "rmse"], pooled_mae=s.loc["pooled", "mae"],
                       pooled_log_rmse=s.loc["pooled", "log_rmse"], pooled_log_mae=s.loc["pooled", "log_mae"],
                       pooled_mase=s.loc["pooled", "mase"])
        rows.append(row)
    return pd.DataFrame(rows)


def plot_alpha(table, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    lasso = table[table.model.str.startswith("lasso")].copy()
    lasso["alpha"] = lasso.model.str.removeprefix("lasso_").astype(float)
    lasso = lasso.sort_values("alpha")
    ols = table.loc[table.model == "linear", "pooled_rmse"].iloc[0]
    fig, ax1 = plt.subplots(figsize=(7, 4))
    ax1.plot(lasso.alpha, lasso.pooled_rmse, "o-", label="Lasso")
    ax1.axhline(ols, ls="--", color="gray", label="Linear regression (no penalty)")
    ax1.set_xscale("log")
    ax1.set_xlabel("Lasso penalty α (standardized features, log1p target)")
    ax1.set_ylabel("Pooled validation RMSE (pickups)")
    ax2 = ax1.twinx()
    ax2.plot(lasso.alpha, lasso.nonzero_coef, "s:", color="tab:orange", label="Non-zero coefficients")
    ax2.set_ylabel("Non-zero coefficients (mean over folds)")
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    # Legend below the axes so it never covers data points.
    ax1.legend(h1 + h2, l1 + l2, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=3,
               fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)


def cross_validate(args, out):
    """Fit all candidate models and reuse fold references for quick tuning scores."""
    df, numeric = load(args.target, args.no_other_service)
    eval_data = evaluate.load_data()
    eval_data = eval_data[eval_data.target == args.target]  # scoring is ~3x faster on one target
    models = make_models(args.alphas)
    log, predictions, prepared = [], {name: [] for name in models}, []
    for fold, train, test in evaluate.validation_splits(df):
        print(f"fold {fold}: train {len(train):,} rows, validate {len(test):,}", flush=True)
        prepared.append(evaluate.prepare_fold(df.iloc[train], df.iloc[test], fold, history=eval_data))
        batches, _, _ = run_split(df, numeric, train, test, fold, args.target, models, log)
        for name, batch in batches.items():
            predictions[name].append(batch)
    (out / "cv_predictions").mkdir(exist_ok=True)
    for name, pred in predictions.items():  # saved before scoring so a scoring error never costs a refit
        pd.concat(pred, ignore_index=True).to_parquet(out / "cv_predictions" / f"{name}.parquet", index=False)
    log = pd.DataFrame(log)
    log.to_csv(out / "cv_runs.csv", index=False)
    table = summarize(predictions, prepared).merge(
        log.groupby("model").agg(nonzero_coef=("nonzero_coef", "mean"), fit_seconds=("fit_seconds", "mean"),
                                 predict_seconds=("predict_seconds", "mean")).reset_index(), on="model")
    table = table.sort_values("pooled_rmse")
    table.to_csv(out / "cv_scores.csv", index=False)
    plot_alpha(table, out / "rmse_vs_alpha.png")
    print(table.round(4).to_string(index=False))
    print(f"\nbest by pooled RMSE: {table.iloc[0].model}")


def final_test(args, out):
    """Refit on 2023, then save the full 2024 report and diagnostic plot."""
    df, numeric = load(args.target, args.no_other_service)
    name = "linear" if args.alpha is None else f"lasso_{args.alpha:g}"
    models = {name: make_models([] if args.alpha is None else [args.alpha])[name]}
    log = []
    fold, train, test = evaluate.final_test_split(df)
    batches, fitted, names = run_split(df, numeric, train, test, fold, args.target, models, log)
    pred = batches[name]
    pred.to_parquet(out / f"test_predictions_{name}.parquet", index=False)  # saved before scoring
    eval_data = evaluate.load_data()
    eval_data = eval_data[eval_data.target == args.target]
    prepared = evaluate.prepare_fold(df.iloc[train], df.iloc[test], fold, history=eval_data)
    tables = evaluate.score_prepared([prepared], [pred.y_pred_log.to_numpy()], mode="full")
    # Keep every aggregate and diagnostic table together; row-level predictions
    # are already saved separately as parquet and would make this report enormous.
    report = {key: json.loads(value.to_json(orient="records", date_format="iso"))
              for key, value in tables.items() if key != "rows"}
    (out / f"test_metrics_{name}.json").write_text(json.dumps(report, indent=2) + "\n")
    pd.DataFrame(log).to_csv(out / f"test_run_{name}.csv", index=False)
    pd.Series(fitted[name].coef_, index=names).sort_values(key=np.abs, ascending=False).to_csv(out / f"test_coef_{name}.csv")
    # Fixed, recognisable zones: Midtown Center, JFK Airport, East Village.
    fig, _ = evaluate.plot_day(pred, day=args.plot_day, target=args.target, fold="test",
                               zones=[161, 132, 79], data=eval_data)
    fig.savefig(out / f"test_day_{name}.png", dpi=150)
    print(tables["scores"].round(4).to_string(index=False))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--target", default="pickups", choices=["pickups", "pickups_yellow", "pickups_fhvhv"])
    p.add_argument("--alphas", type=float, nargs="+", default=list(DEFAULT_ALPHAS))
    p.add_argument("--no-other-service", action="store_true", help="drop the other service's past pickups")
    p.add_argument("--final-test", action="store_true", help="refit on 2023 and score 2024")
    p.add_argument("--alpha", type=float, default=None, help="Lasso alpha for --final-test (omit for OLS)")
    p.add_argument("--plot-day", default="2024-03-14")
    args = p.parse_args(argv)
    suffix = "_no_other" if args.no_other_service else ""
    out = ROOT / "reports/linear" / f"{args.target}{suffix}"
    out.mkdir(parents=True, exist_ok=True)
    if args.final_test:
        settings = "settings_test_linear.json" if args.alpha is None else f"settings_test_lasso_{args.alpha:g}.json"
    else:
        settings = "settings.json"
    (out / settings).write_text(json.dumps({**vars(args), "feature_version": VERSION}, indent=2))
    (final_test if args.final_test else cross_validate)(args, out)


if __name__ == "__main__":
    main()
