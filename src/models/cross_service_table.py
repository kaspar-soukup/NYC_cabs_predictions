"""Collect the cross-service experiment into one table (project plan, step 4.2).

For each target (yellow taxi, high-volume ride-hail) and each linear model, the
table shows pooled validation RMSE using only that service's past activity and
with the other service's past pickups added, plus the change. Lasso alpha is
chosen once, by pooled RMSE in the own-service setting, and held fixed in both
settings, so the only difference between the two columns is the added input.

Run after the four CV runs:

    python -m src.models.cross_service_table
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "reports/linear"
TARGETS = {"pickups_yellow": "Yellow taxi", "pickups_fhvhv": "High-volume ride-hail (FHVHV)"}


def pick(own, both, kind):
    """Same model in both settings: linear, or the Lasso alpha that is best on own-service data."""
    if kind == "linear":
        name = "linear"
    else:
        name = own[own.model.str.startswith("lasso")].sort_values("pooled_rmse").iloc[0].model
    return own.set_index("model").loc[name], both.set_index("model").loc[name], name


def main():
    records = []
    for target, label in TARGETS.items():
        own = pd.read_csv(BASE / f"{target}_no_other" / "cv_scores.csv")
        both = pd.read_csv(BASE / target / "cv_scores.csv")
        for kind, name in [("linear", "Linear regression"), ("lasso", "Lasso")]:
            a, b, setting = pick(own, both, kind)
            records.append({
                "target": label, "model": name, "setting": setting,
                "rmse_own_only": a.pooled_rmse, "rmse_with_other": b.pooled_rmse,
                "change_rmse": b.pooled_rmse - a.pooled_rmse,
                "change_pct": 100 * (b.pooled_rmse - a.pooled_rmse) / a.pooled_rmse,
                "mae_own_only": a.pooled_mae, "mae_with_other": b.pooled_mae,
            })
    table = pd.DataFrame(records)
    table.to_csv(BASE / "cross_service.csv", index=False)
    show = table[["target", "model", "setting", "rmse_own_only", "rmse_with_other", "change_rmse",
                  "change_pct"]].round(3)
    (BASE / "cross_service.md").write_text(show.to_markdown(index=False) + "\n")
    print(show.to_string(index=False))


if __name__ == "__main__":
    main()
