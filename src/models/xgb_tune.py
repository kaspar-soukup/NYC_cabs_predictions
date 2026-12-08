"""Staged hyperparameter search for XGBoost on combined pickups.

Run from the repository root:

    python -m src.models.xgb_tune run --grid sweep --folds 1,2,3     # stage 1: one setting at a time
    python -m src.models.xgb_tune run --grid combine --folds 1,2,3   # stage 2: stronger and combined settings
    python -m src.models.xgb_tune run --grid bracket --folds 1,2,3   # stage 2, second pass
    python -m src.models.xgb_tune run --grid final                   # stage 3: finalists and controls, five folds
    python -m src.models.xgb_tune summary                            # tables and figures from tuning_runs.csv
    python -m src.models.xgb_tune lock --candidate <label> --trees <n>

Stages 1 and 2 screen on folds 1-3 (validation months July-September 2023). Stage 3 runs the
finalists and the controls on all five folds; only five-fold results can be locked.

Each candidate is fitted once per fold with its largest tree count. Predictions from the first k
trees (iteration_range) are exactly those of a model stopped after k rounds, so the validation
error at every smaller tree count comes from the same fit. Results are appended to
reports/xgboost/pickups/tuning_runs.csv one (candidate, fold) at a time, so an interrupted search
resumes where it stopped.

The only selection metric is pickup-count RMSE pooled over all eligible rows of the folds in
question: sqrt(sum of squared errors / rows), with the evaluator's max(expm1(pred), 0) transform.
`xgb cv` checks that this number equals the shared evaluator's pooled RMSE. The number of trees is
chosen like every other setting: one common count for all folds, by the pooled metric.
"""
import argparse
import json
import subprocess
import time

import numpy as np
import pandas as pd

from src import evaluate
from src.models import xgb

TARGET = "pickups"
OUT = xgb.REPORTS / TARGET
RUNS = OUT / "tuning_runs.csv"
PARAMS = list(xgb.DEFAULT_PARAMS)
SHORT = {"learning_rate": "lr", "max_depth": "d", "min_child_weight": "mcw", "subsample": "ss",
         "colsample_bytree": "cs", "reg_alpha": "a", "reg_lambda": "l"}
LABEL = {"learning_rate": "Learning rate", "max_depth": "Maximum depth", "min_child_weight": "Minimum child weight",
         "subsample": "Row subsample", "colsample_bytree": "Column subsample per tree",
         "reg_alpha": "L1 penalty (alpha)", "reg_lambda": "L2 penalty (lambda)"}
TREE_GRID = (10, 25, 50, 75, 100, 150, 200, 250, 300, 400, 500, 600, 800, 1000, 1250, 1500, 2000, 2500, 3000,
             3500, 4000)
MAX_TREES = 4000  # the budget: no candidate is given more trees than this

# Stage 1 controls. Learning rate and depth move around the library defaults, i.e. the untuned
# model with a longer tree budget. The leaf-level settings (minimum child weight, subsampling,
# L1/L2) move around a depth-10 tree: its leaves are small enough for those settings to act.
# Two of them are repeated on the default depth-6 tree to measure that contrast.
REFERENCE = dict(xgb.DEFAULT_PARAMS)
DEEP = {**REFERENCE, "max_depth": 10}
CONTROL_LABEL = {"default": "library defaults (depth 6)", "deep": "depth 10, other settings at their defaults"}
# (setting, control, levels): one setting moves, everything else stays at the control.
AXES = [
    ("learning_rate", "default", (0.1, 0.3, 1.0)),
    ("max_depth", "default", (2, 4, 6, 8, 10, 12)),
    ("min_child_weight", "deep", (1, 10, 100, 1000)),
    ("subsample", "deep", (0.5, 0.75, 1.0)),
    ("colsample_bytree", "deep", (0.5, 0.75, 1.0)),
    ("reg_alpha", "deep", (0, 10, 100)),
    ("reg_lambda", "deep", (0, 1, 10, 100)),
    ("min_child_weight", "default", (1, 1000)),
    ("reg_lambda", "default", (1, 100)),
]
CONTROLS = {"default": REFERENCE, "deep": DEEP}
# Largest tree count per depth at learning rate 0.3, set from a fold-1 probe so that the lowest
# point of the validation curve falls inside the fitted range. Scaled by 0.3 / learning rate.
DEPTH_TREES = {2: 1500, 4: 1000, 6: 800, 8: 500, 10: 300, 12: 250}


def budget(params):
    """Tree budget of one candidate; `best_trees == max_trees` in the tables flags one that was too small."""
    trees = DEPTH_TREES[int(params["max_depth"])] * 0.3 / params["learning_rate"]
    return int(min(3000, 50 * round(trees / 50)))  # stage 1 stopped at 3,000; later stages go up to MAX_TREES


def candidate(max_trees=None, seed=xgb.SEED, base=REFERENCE, **changes):
    params = {**base, **changes}
    return {**params, "max_trees": max_trees or budget(params), "seed": seed}


def cid(c):
    """Stable label, e.g. lr0.3_d6_mcw1_ss1_cs1_a0_l1 (with _s<seed> when the seed is not the default)."""
    label = "_".join(f"{SHORT[p]}{float(c[p]):g}" for p in PARAMS)
    return label if c.get("seed", xgb.SEED) == xgb.SEED else f"{label}_s{c['seed']}"


def unique(candidates):
    seen, grid = set(), []
    for c in candidates:
        if cid(c) not in seen:
            seen.add(cid(c))
            grid.append(c)
    return grid


def sweep_grid():
    """Stage 1: both controls and every one-at-a-time move away from them."""
    grid = []
    for name, control, levels in AXES:
        base = CONTROLS[control]
        grid += [candidate(base=base)] + [candidate(base=base, **{name: level}) for level in levels]
    return unique(grid)


def combine_grid():
    """Stage 2, first pass: the two settings that helped most in stage 1, with room to finish.

    Stage 1 stopped the depth-6 runs with a large L2 penalty or minimum child weight at their
    800-tree budget while they were still improving, and both were the largest value tried. So:
    the same two runs with 2,000 trees, a ten times larger L2 penalty, both settings together,
    and the L2 penalty on a deeper tree.
    """
    return [candidate(max_trees=2000, reg_lambda=100.0),
            candidate(max_trees=2000, reg_lambda=1000.0),
            candidate(max_trees=2000, min_child_weight=1000.0),
            candidate(max_trees=2000, reg_lambda=100.0, min_child_weight=1000.0),
            candidate(max_trees=1200, max_depth=8, reg_lambda=100.0)]


def bracket_grid():
    """Stage 2, second pass: the best L2 penalty (1,000) was again the largest tried.

    One step further up, the minimum child weight on top of it, and a shallower tree with it
    (depth 8 was already worse than depth 6 at the same penalty). The larger penalty won again
    and was still improving at 3,000 trees, so one more step up closes the range at the budget.
    """
    return [candidate(max_trees=3000, reg_lambda=10000.0),
            candidate(max_trees=2000, reg_lambda=1000.0, min_child_weight=1000.0),
            candidate(max_trees=3000, max_depth=4, reg_lambda=1000.0),
            candidate(max_trees=MAX_TREES, reg_lambda=100000.0)]


def final_grid():
    """Stage 3, all five folds: learning rate 0.3 / 0.1 crossed with the L2 penalty, at the tree budget.

    Controls: the library defaults with room to finish, only the learning rate lowered, only the
    L2 penalty raised. Finalists: the two slowest learners that can still finish within the
    budget, i.e. the largest useful penalty at rate 0.3, and rate 0.1 with the penalty one step down.
    """
    return [candidate(max_trees=1500),
            candidate(learning_rate=0.1),
            candidate(max_trees=2000, reg_lambda=1000.0),
            candidate(max_trees=MAX_TREES, reg_lambda=10000.0),
            candidate(max_trees=MAX_TREES, learning_rate=0.1, reg_lambda=1000.0)]


GRIDS = {"sweep": sweep_grid, "combine": combine_grid, "bracket": bracket_grid, "final": final_grid}
SCREEN_FOLDS = ("1", "2", "3")  # validation months July-September 2023; stages 1 and 2 screen on these
ALL_FOLDS = ("1", "2", "3", "4", "5")
FOLD_TEXT = {SCREEN_FOLDS: "folds 1-3", ALL_FOLDS: "all five folds"}
SCREEN_TEXT = FOLD_TEXT[SCREEN_FOLDS]


def tree_counts(max_trees):
    return [k for k in TREE_GRID if k < max_trees] + [max_trees]


# ------------------------------------------------------------------ running
def run(grid_name, folds, threads=xgb.THREADS):
    grid = GRIDS[grid_name]()
    done = {}  # (candidate, fold) -> largest tree count already fitted
    if RUNS.exists():
        done = load_runs().groupby(["candidate", "fold"]).max_trees.max().to_dict()
    df = xgb.load(TARGET)
    features = xgb.feature_columns(df.columns, TARGET)
    print(f"grid {grid_name}: {len(grid)} candidates, {len(features)} features, folds {sorted(folds)}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    for fold, train, test in evaluate.validation_splits(df):
        # A candidate is fitted again only when a later stage asks for more trees than it had.
        pending = [c for c in grid if done.get((cid(c), fold), 0) < c["max_trees"]]
        if fold not in folds or not pending:
            continue
        xgb.check_split(df, train, test, fold)
        # Encode once per fold (categories from this fold's training rows); all candidates share it.
        encoder = xgb.CategoryEncoder().fit(df.iloc[train])
        X_train, y_train = encoder.transform(df.iloc[train][features]), df["y"].to_numpy()[train]
        X_test = encoder.transform(df.iloc[test][features])
        actual = df["actual"].to_numpy()[test]
        log_actual = np.log1p(actual)
        for c in pending:
            model = xgb.make_model({p: c[p] for p in PARAMS}, c["max_trees"], c["seed"], threads)
            t0 = time.perf_counter()
            model.fit(X_train, y_train, verbose=False)
            fit_seconds = time.perf_counter() - t0
            rows = []
            for k in tree_counts(c["max_trees"]):
                pred_log = model.predict(X_test, iteration_range=(0, k)).astype(np.float64)
                error = np.maximum(np.expm1(pred_log), 0) - actual
                rows.append({"grid": grid_name, "candidate": cid(c), "fold": fold, "trees": k, "n": len(test),
                             "sse": float(np.sum(error ** 2)), "sae": float(np.sum(np.abs(error))),
                             "sse_log": float(np.sum((pred_log - log_actual) ** 2)),
                             "n_train": len(train), "max_trees": c["max_trees"],
                             "fit_seconds": round(fit_seconds, 2), **{p: c[p] for p in PARAMS},
                             "seed": c["seed"], "threads": threads})
            if (cid(c), fold) in done:  # replaced by the longer fit
                old = load_runs()
                old[~((old.candidate == cid(c)) & (old.fold == fold))].to_csv(RUNS, index=False)
            pd.DataFrame(rows).to_csv(RUNS, mode="a", header=not RUNS.exists(), index=False)
            best = min(rows, key=lambda r: r["sse"])
            print(f"  [{(time.perf_counter() - started) / 60:5.1f} min] fold {fold} {cid(c):<34} "
                  f"{c['max_trees']:>4} trees fit {fit_seconds:6.1f}s  best fold RMSE "
                  f"{np.sqrt(best['sse'] / best['n']):.3f} at {best['trees']} trees", flush=True)
        del X_train, X_test
    summary()


# ------------------------------------------------------------------ tables
def load_runs():
    return pd.read_csv(RUNS, dtype={"fold": str})


def pooled_table(runs, folds):
    """Pooled metrics per (candidate, tree count) over `folds`.

    Only candidates and tree counts fitted on every one of `folds` are kept, so every row of the
    table is computed on the same validation rows: all eligible rows of those folds.
    """
    part = runs[runs.fold.isin(folds)]
    keys = ["candidate", "trees"]
    table = part.groupby(keys, sort=False).agg(
        grid=("grid", lambda s: "+".join(dict.fromkeys(s))), covered=("fold", "nunique"), n=("n", "sum"),
        sse=("sse", "sum"), sae=("sae", "sum"), sse_log=("sse_log", "sum"), max_trees=("max_trees", "min"),
        seed=("seed", "first"), **{p: (p, "first") for p in PARAMS})
    table = table[table.covered == len(folds)].drop(columns="covered")
    table.insert(1, "folds", "+".join(folds))
    table["pooled_rmse"] = np.sqrt(table.sse / table.n)
    table["pooled_mae"] = table.sae / table.n
    table["pooled_log_rmse"] = np.sqrt(table.sse_log / table.n)
    by_fold = part.assign(rmse=np.sqrt(part.sse / part.n)).pivot_table(index=keys, columns="fold", values="rmse")
    by_fold.columns = [f"rmse_fold_{f}" for f in by_fold.columns]
    return table.drop(columns=["sse", "sae", "sse_log"]).join(by_fold).reset_index()


def best_table(runs, folds):
    """Each candidate fitted on all of `folds`, at its best tree count pooled over those folds, best first.

    `fit_seconds` is the time to fit `max_trees` trees, summed over those folds. `last_step_change`
    is the error at `max_trees` minus the error at `previous_trees`, the tree count evaluated just
    before it: clearly negative means the run was still improving when it stopped.
    """
    pooled = pooled_table(runs, folds)
    if pooled.empty:
        return pd.DataFrame()
    best = pooled.loc[pooled.groupby("candidate").pooled_rmse.idxmin()].rename(
        columns={"trees": "best_trees", "pooled_rmse": "best_rmse"})
    last = pooled[pooled.trees == pooled.max_trees].set_index("candidate").pooled_rmse.rename("rmse_at_max_trees")
    before = pooled[pooled.trees < pooled.max_trees].sort_values("trees").groupby("candidate").tail(1).set_index(
        "candidate")[["trees", "pooled_rmse"]].rename(columns={"trees": "previous_trees", "pooled_rmse": "previous"})
    seconds = runs[runs.fold.isin(folds)].drop_duplicates(["candidate", "fold"]).groupby(
        "candidate").fit_seconds.sum().rename("fit_seconds")
    best = best.join(last, on="candidate").join(before, on="candidate").join(seconds, on="candidate")
    best["last_step_change"] = best.rmse_at_max_trees - best.previous
    columns = ["candidate", "grid", "folds", "n", "best_trees", "best_rmse", "max_trees", "rmse_at_max_trees",
               "previous_trees", "last_step_change", "pooled_mae", "pooled_log_rmse",
               *[c for c in best if c.startswith("rmse_fold_")], "fit_seconds", "seed", *PARAMS]
    return best[columns].sort_values("best_rmse", ignore_index=True)


def on_axis(table, name, control):
    """Rows of `table` where every setting except `name` sits at the control's value."""
    base = CONTROLS[control]
    keep = np.logical_and.reduce([np.isclose(table[p], base[p]) for p in PARAMS if p != name])
    return table[keep & (table.seed == xgb.SEED)]


def effects_table(best):
    """Every candidate that differs from a control in one setting only, from one `best_table`.

    Stage 1 declares the axes (AXES); a later stage's candidate that lies on one of them (for
    example a larger L2 penalty on the default tree) is listed on it too, with its own `grid`.
    """
    rows = []
    for name, control in dict.fromkeys((name, control) for name, control, _ in AXES):
        axis = on_axis(best, name, control).sort_values(name) if len(best) else best
        for _, r in axis.iterrows():
            rows.append({"parameter": name, "control": control, "value": r[name],
                         "is_control": bool(np.isclose(r[name], CONTROLS[control][name])), "grid": r.grid,
                         "folds": r.folds, "best_trees": int(r.best_trees), "best_rmse": r.best_rmse,
                         "max_trees": int(r.max_trees), "rmse_at_max_trees": r.rmse_at_max_trees,
                         "previous_trees": int(r.previous_trees), "last_step_change": r.last_step_change,
                         "fit_seconds": r.fit_seconds, "candidate": r.candidate})
    table = pd.DataFrame(rows)
    if len(table):
        at_control = table[table.is_control].set_index(["parameter", "control"]).best_rmse
        table["change_vs_control"] = table.best_rmse - pd.MultiIndex.from_frame(
            table[["parameter", "control"]]).map(at_control.get).to_numpy(dtype=float)
    return table


def summary():
    """Rebuild every tuning table and figure from tuning_runs.csv.

    tuning_screen.csv / tuning_effects.csv and the figures: every candidate, pooled over folds 1-3.
    tuning_best.csv: the candidates that were run on all five folds. tuning_curves.csv: the pooled
    error at every tree count behind both.
    """
    runs = load_runs()
    screen_curves, final_curves = pooled_table(runs, SCREEN_FOLDS), pooled_table(runs, ALL_FOLDS)
    pd.concat([screen_curves, final_curves], ignore_index=True).to_csv(OUT / "tuning_curves.csv", index=False)
    screen, final = best_table(runs, SCREEN_FOLDS), best_table(runs, ALL_FOLDS)
    screen.to_csv(OUT / "tuning_screen.csv", index=False)
    final.to_csv(OUT / "tuning_best.csv", index=False)
    effects = effects_table(screen)
    effects.to_csv(OUT / "tuning_effects.csv", index=False)
    if len(effects):
        plot_tree_curves(screen_curves, "learning_rate", "default", OUT / "tuning_trees_by_learning_rate.png")
        plot_tree_curves(screen_curves, "max_depth", "default", OUT / "tuning_trees_by_depth.png",
                         levels=(2, 4, 6, 8, 12))
        plot_effects(effects, OUT / "tuning_effects.png")
    show = ["candidate", "grid", "best_trees", "max_trees", "best_rmse", "rmse_at_max_trees", "fit_seconds"]
    for table, folds in ((screen, SCREEN_FOLDS), (final, ALL_FOLDS)):
        if len(table):
            print(f"\npooled over {FOLD_TEXT[folds]} ({int(table.n.iloc[0]):,} validation rows), "
                  f"{len(table)} candidates:")
            print(table[show].round(4).to_string(index=False))
    return final


def lock(candidate_id, trees, name):
    """Write the chosen settings to locked_config.json. Must happen before any 2024 score exists."""
    tested = [d for d in ("pickups", "pickups_native_na") if xgb.final_scores_file(xgb.REPORTS / d)]
    if tested:
        raise SystemExit(f"the 2024 test has already been scored ({tested}); the settings cannot be changed")
    pooled = pooled_table(load_runs(), ALL_FOLDS)
    hit = pooled[(pooled.candidate == candidate_id) & (pooled.trees == trees)]
    if len(hit) != 1:
        raise SystemExit(f"no five-fold result for {candidate_id} at {trees} trees in {RUNS}")
    r = hit.iloc[0]
    import pyarrow.parquet as pq
    columns = pq.read_schema(xgb.PROCESSED / f"features_{xgb.VERSION}_{TARGET}.parquet").names
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=xgb.ROOT).stdout.strip()
    record = {
        "name": name,
        "params": {p: int(r[p]) if p == "max_depth" else float(r[p]) for p in PARAMS},
        "n_estimators": int(trees), "seed": int(r.seed), "threads": xgb.THREADS,
        "gap_fill": True,
        # Scored on 2024 once, next to the locked model, and never used for a decision.
        "declared_ablations": ["native_missing"],
        "features": xgb.feature_columns(columns, TARGET),
        "selected_by": {"metric": "pickup-count RMSE pooled over all eligible rows of the five validation folds",
                        "candidate": candidate_id, "pooled_rmse": float(r.pooled_rmse), "rows": int(r.n),
                        "source": "reports/xgboost/pickups/tuning_curves.csv"},
        "locked_at": pd.Timestamp.now(tz="America/New_York").isoformat(timespec="seconds"),
        "git_head_at_lock": commit,
    }
    xgb.LOCKED.write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps({k: v for k, v in record.items() if k != "features"}, indent=2))


# ------------------------------------------------------------------ figures
INK, MUTED, GRID, AXIS, SURFACE = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#ffffff"
BLUE, ORANGE = "#257de0", "#f47230"
# One-hue ramps for ordered levels (light to dark); both pass the palette validator's ordinal checks.
RAMP4 = ["#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]
RAMP5 = ["#84b9f3", "#519ced", "#257de0", "#1b64be", "#0e3d7e"]


def pyplot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": ["Helvetica Neue", "Arial", "DejaVu Sans"], "font.size": 9,
                         "text.color": INK, "axes.labelcolor": MUTED, "axes.edgecolor": AXIS,
                         "xtick.color": MUTED, "ytick.color": MUTED, "axes.titlesize": 10,
                         "axes.titleweight": "regular", "figure.facecolor": SURFACE, "axes.facecolor": SURFACE})
    return plt


def style(ax, grid_axis="y"):
    """Recessive chrome: hairline solid grid, no top/right spines, muted ticks."""
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
        ax.spines[side].set_linewidth(0.8)
    ax.tick_params(length=0)


MARKER = {"marker": "o", "markersize": 6.5, "markeredgecolor": SURFACE, "markeredgewidth": 1.5}


def plot_tree_curves(full, name, control, path, levels=None):
    """Pooled validation RMSE against the number of trees, one line per level of one setting."""
    plt = pyplot()
    axis = on_axis(full, name, control)
    levels = [v for v in (levels or dict((n, l) for n, c, l in AXES if c == control)[name])
              if np.isclose(axis[name], v).any()]
    if not levels:
        return
    ramp = RAMP4 if len(levels) <= 4 else RAMP5
    if len(levels) == 3:
        ramp = [RAMP5[0], RAMP5[2], RAMP5[4]]
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    shown = axis[np.logical_or.reduce([np.isclose(axis[name], v) for v in levels])]
    lowest = shown.pooled_rmse.min()
    for color, level in zip(ramp, levels):
        curve = shown[np.isclose(shown[name], level)].sort_values("trees")
        ax.plot(curve.trees, curve.pooled_rmse, color=color, linewidth=2, solid_capstyle="round",
                label=f"{level:g}")
        low = curve.loc[curve.pooled_rmse.idxmin()]
        ax.plot([low.trees], [low.pooled_rmse], color=color, linestyle="none", **MARKER)
    ax.set_xscale("log")
    ticks = [t for t in (10, 25, 50, 100, 250, 500, 1000, 2500) if t <= shown.trees.max()]
    ax.set_xticks(ticks, [f"{t:,}" for t in ticks])
    ax.minorticks_off()
    ax.set_ylim(lowest - 0.3, min(shown.pooled_rmse.max(), lowest + 6) + 0.3)
    ax.set_xlabel("Number of trees (log scale)")
    ax.set_ylabel(f"Validation RMSE pooled over {SCREEN_TEXT} (pickups)")
    ax.set_title(f"{LABEL[name]}: error against number of trees\n"
                 f"other settings: {CONTROL_LABEL[control]}; dots mark each line's lowest point", loc="left")
    ax.legend(title=LABEL[name], frameon=False, loc="upper right", labelcolor=MUTED)
    style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_effects(effects, path):
    """Small multiples, one panel per leaf-level setting: change in pooled RMSE from the control.

    Every point is one candidate at its own best tree count, pooled over the screening folds.
    Where the same setting was also moved on the default depth-6 tree, a second line shows it.
    """
    plt = pyplot()
    names = [n for n in ("min_child_weight", "reg_lambda", "reg_alpha", "subsample", "colsample_bytree")
             if ((effects.parameter == n) & (effects.control == "deep")).any()]
    if not names:
        return
    fig, axes = plt.subplots(2, 3, figsize=(10.5, 6.0), sharey=True)
    series = (("deep", BLUE, "Depth-10 tree"), ("default", ORANGE, "Depth-6 tree (library default)"))
    handles = {}
    for ax, name in zip(axes.ravel(), names):
        ticks = sorted(effects[effects.parameter == name].value.unique())
        position = {v: i for i, v in enumerate(ticks)}
        ax.axhline(0, color=AXIS, linewidth=0.8)
        for control, color, label in series:
            part = effects[(effects.parameter == name) & (effects.control == control)].sort_values("value")
            if len(part) < 2:
                continue
            handles[label], = ax.plot([position[v] for v in part.value], part.change_vs_control, color=color,
                                      linewidth=2, **MARKER)
            capped = part[part.best_trees == part.max_trees]  # lowest error at the last tree count fitted
            ax.plot([position[v] for v in capped.value], capped.change_vs_control, linestyle="none", marker="o",
                    markersize=6.5, markerfacecolor=SURFACE, markeredgecolor=color, markeredgewidth=1.5)
        ax.set_xticks(range(len(ticks)), [f"{v:g}" if v < 10000 else f"{v / 1000:g}k" for v in ticks])
        ax.set_title(LABEL[name], loc="left")
        style(ax)
    for ax in axes.ravel()[len(names):]:
        ax.set_visible(False)
    for ax in axes[:, 0]:
        ax.set_ylabel(f"Change in validation RMSE, {SCREEN_TEXT}\n(pickups; below zero is better)")
    fig.suptitle("One setting changed at a time: change from the run with that setting at its default\n"
                 "each run at its best number of trees; a hollow dot was still improving at the last tree fitted",
                 x=0.01, ha="left", fontsize=10)
    fig.legend(handles.values(), handles.keys(), frameon=False, loc="lower right", bbox_to_anchor=(0.97, 0.12),
               labelcolor=MUTED, title="Other settings", alignment="left")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = p.add_subparsers(dest="command", required=True)
    r = commands.add_parser("run", help="fit the candidates of one grid")
    r.add_argument("--grid", required=True, choices=sorted(GRIDS))
    r.add_argument("--folds", default="1,2,3,4,5", help="comma-separated folds (1,2,3 to screen)")
    r.add_argument("--threads", type=int, default=xgb.THREADS)
    commands.add_parser("summary", help="rebuild tables and figures from tuning_runs.csv")
    k = commands.add_parser("lock", help="write locked_config.json from one five-fold result")
    k.add_argument("--candidate", required=True, help="candidate label in tuning_runs.csv")
    k.add_argument("--trees", type=int, required=True)
    k.add_argument("--name", default="tuned")
    args = p.parse_args(argv)
    if args.command == "run":
        run(args.grid, set(args.folds.split(",")), args.threads)
    elif args.command == "lock":
        lock(args.candidate, args.trees, args.name)
    else:
        summary()


if __name__ == "__main__":
    main()
