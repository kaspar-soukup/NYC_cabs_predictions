# Random Forest results

The notebook uses the shared feature data and evaluator and loads saved experimental scores by default. Build or obtain the processed datasets according to the team repository instructions before running it. Other model comparison CSVs must also be available in their original repository paths.

Row-level predictions are stored separately, as required by the repository .gitignore. Restore the original prediction files at their original relative paths from the experiment archive and set VERIFY_PREDICTIONS=True to independently rescore them. The default mode checks saved scores and non-prediction output hashes; it does not independently rescore predictions. Original batch manifests and execution records are retained for traceability.

Final metrics and diagnostics are collected in pickups/test_metrics.json, using the same keys as the XGBoost metrics report.

RUN_INITIAL_TRAINING and RUN_CV_TRAINING are optional training controls; tuning and training-size loops use existing checkpoints. This notebook is not a full from-scratch training entrypoint for all final and cross-service experiments.

## Model scripts

The model module uses the original four ordinal-encoded categorical inputs, including month, and median imputation of numerical inputs fitted on training rows. The locked settings are unchanged. The original preliminary hyperparameter screening remains in the notebook. Run from the repository root after obtaining shared processed data:

```bash
python -m pytest -q tests/test_random_forest.py
python -m src.models.random_forest --mode cv --out reports/random_forest_rerun/cv
python -m src.models.random_forest --mode test --out reports/random_forest_rerun/test
python -m src.models.random_forest_extras learning-curve --out reports/random_forest_rerun/size
python -m src.models.random_forest_extras cross-service --out reports/random_forest_rerun/service
python -m src.models.random_forest_extras plot-day
```

The last command uses saved predictions (restore the prediction archive first) and the same March 14, 2024 date and zones 161, 132, 79 as XGBoost. The generated three-zone figure is included at pickups/test_day.png. Regenerating it requires a Parquet-capable environment and the saved predictions. The newly extracted training scripts have not been run on full data. Original results and provenance records remain authoritative. The standardized CSVs retain RF-specific fields rather than mislabel tracemalloc as process RSS. Runtime and memory comparisons are descriptive, not controlled same-machine benchmarks.
