"""Collect the cross-service experiment into one table (project plan, step 4.2).

For each target (yellow taxi, high-volume ride-hail) and each linear model, the
table shows pooled validation RMSE using only that service's past activity and
with the other service's past pickups added, plus the change. Lasso alpha is
reselected by pooled RMSE within each setting, so both columns are tuned fairly.

Run after the four CV runs:

    python -m src.models.cross_service_table
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "reports/linear"
TARGETS = {"pickups_yellow": "Yellow taxi", "pickups_fhvhv": "High-volume ride-hail (FHVHV)"}


def best(scores, kind):
    rows = scores[scores.model == "linear"] if kind == "linear" else scores[scores.model.str.startswith("lasso")]
    return rows.sort_values("pooled_rmse").iloc[0]


def main():
    records = []
    for target, label in TARGETS.items():
        own = pd.read_csv(BASE / f"{target}_no_other" / "cv_scores.csv")
        both = pd.read_csv(BASE / target / "cv_scores.csv")
        for kind, name in [("linear", "Linear regression"), ("lasso", "Lasso")]:
            a, b = best(own, kind), best(both, kind)
            records.append({
                "target": label, "model": name,
                "setting_own_only": a.model, "rmse_own_only": a.pooled_rmse,
                "setting_with_other": b.model, "rmse_with_other": b.pooled_rmse,
                "change_rmse": b.pooled_rmse - a.pooled_rmse,
                "change_pct": 100 * (b.pooled_rmse - a.pooled_rmse) / a.pooled_rmse,
                "mae_own_only": a.pooled_mae, "mae_with_other": b.pooled_mae,
            })
    table = pd.DataFrame(records)
    table.to_csv(BASE / "cross_service.csv", index=False)
    show = table[["target", "model", "rmse_own_only", "rmse_with_other", "change_rmse", "change_pct",
                  "setting_own_only", "setting_with_other"]].round(3)
    (BASE / "cross_service.md").write_text(show.to_markdown(index=False) + "\n")
    print(show.to_string(index=False))


if __name__ == "__main__":
    main()
