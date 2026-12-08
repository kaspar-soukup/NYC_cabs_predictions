"""Run with: python -m src.models.mean [--output models/mean]."""
import argparse
from pathlib import Path

import pandas as pd

from src import evaluate


def cross_validate(rows):
    """Predict and score each target's five validation periods."""
    rows = evaluate.load_data(rows)
    batches, prepared, ordered = [], [], []
    for target in rows.target.unique():
        target_rows = rows[rows.target == target]
        for fold, train, validation in evaluate.validation_splits(target_rows):
            train_rows = target_rows.iloc[train]
            # Missing actuals are not eligible for evaluation.
            validation_rows = target_rows.iloc[validation].dropna(subset=["actual"])
            # The reference averages training counts by zone and local weekday/hour,
            # then returns log1p predictions in the same order as validation_rows.
            batch = evaluate.historical_mean(train_rows, validation_rows, fold)
            prepared.append(evaluate.prepare_fold(train_rows, validation_rows, fold, history=target_rows))
            batches.append(batch)
            ordered.append(batch.y_pred_log.to_numpy())
    return pd.concat(batches, ignore_index=True), evaluate.score_prepared(prepared, ordered, mode="full")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("models/mean"))
    args = parser.parse_args()
    predictions, tables = cross_validate(evaluate.load_data())
    args.output.mkdir(parents=True, exist_ok=True)
    predictions.to_parquet(args.output / "cv_predictions.parquet", index=False)
    # Save all score and diagnostic tables; row-level scores are in predictions.
    for name, table in tables.items():
        if name != "rows":
            table.to_csv(args.output / f"cv_{name}.csv", index=False)
    print(tables["scores"].to_string(index=False))
    print(f"Results saved to {args.output}")


if __name__ == "__main__":
    main()
