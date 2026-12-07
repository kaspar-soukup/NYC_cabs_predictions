# Using shared evaluation

Run `python -m examples.evaluation_example` for a small common-row service comparison. The example uses a fixture and passes `history=`; normal runs load `data/processed/features_{target}_v1.parquet` automatically. Targets are `yellow`, `fhvhv`, and `combined`. Missing or incompatible feature versions are rejected.

```python
import numpy as np
from src import evaluate

for fold, train_positions, validation_positions in evaluate.validation_splits(rows):
    training = rows.iloc[train_positions]
    validation = rows.iloc[validation_positions].reset_index(drop=True)
    # Fit all learned preprocessing and the model on training only.
    model.fit(training[features], np.log1p(training.actual))
    predicted_rows = validation[["hour_utc", "zone_id"]].copy()
    predicted_rows["y_pred_log"] = model.predict(validation[features])
    results = evaluate.score(predicted_rows, validation, target="yellow", fold=fold)
```

Pass one prediction per supplied row, including rows whose actual is missing; these are excluded consistently from scoring. A keyed prediction DataFrame must be in exactly the same order as the supplied rows and its keys are checked. An unkeyed array must also be in that order, which the evaluator cannot independently verify. Compare own-service and cross-service models using exactly the same validation rows; fit imputation, encoding and scaling on each training fold only. Count-scale predictions use `expm1` with a zero floor. The `common` scores use only rows with a valid weekly reference for both model and benchmark. MASE uses the corresponding training split's valid 168-hour pairs and is unavailable for a zero or undefined denominator.

For model selection pool the five fold errors across rows: `sqrt(sum(n_fold * rmse_fold**2) / sum(n_fold))`, using the `all` model scores and identical eligible rows. For the final test use `final_test_split`, train on 2023 and score with `fold="test"`. `plot_day` and the legacy prediction-table interface remain available for existing workflows; see [the provisional contract](evaluation-data-contract.md).
