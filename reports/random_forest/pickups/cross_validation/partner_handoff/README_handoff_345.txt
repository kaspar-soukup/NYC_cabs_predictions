Random Forest official CV: combined pickups, folds 3–5 only.
These results use the screened depth-20 configuration; do not merge them with the initial depth-12 Fold 1.
Append rf_cv_folds3_4_5_scores.csv to the official folds 1–2 score tables.
Append rf_cv_folds3_4_5_predictions.parquet to official folds 1–2 predictions using the shared evaluator's schema. Check that all folds use the same features, data version, fitted preprocessing, model parameters, and random seed.
Pooled RMSE across all five folds = sqrt(sum(n_i * rmse_i^2) / sum(n_i)).
Compare fit time/RSS only with appropriate hardware and measurement qualifications.
