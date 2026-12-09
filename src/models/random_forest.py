"""Random forest using the same preprocessing and locked settings as the RF notebook."""
import argparse
import json
from pathlib import Path
import time
import tracemalloc
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder

ROOT = Path(__file__).resolve().parents[2]
PROCESSED = ROOT / 'data/processed'
VERSION = 'v1'
CATEGORICAL = ['zone_id', 'borough', 'hour_of_week', 'month']
NOT_FEATURES = {'hour_utc', 'target', 'actual', 'y', 'feature_version'}
PARAMS = dict(n_estimators=50, max_depth=20, min_samples_leaf=5,
              max_features=0.5, n_jobs=2, random_state=42, bootstrap=True)
EVAL_COLS = ['target', 'hour_utc', 'zone_id', 'actual', 'borough']
PLOT_DAY = '2024-03-14'
PLOT_ZONES = [161, 132, 79]


def feature_lists(df, target='pickups', with_other=True):
    cat = list(CATEGORICAL)
    num = [c for c in df.columns if c not in NOT_FEATURES and c not in cat]
    if target != 'pickups':
        num = [c for c in num if not c.startswith(('dropoffs_', 'duration_'))]
        if not with_other:
            num = [c for c in num if not c.startswith('other_')]
    return cat, num


def build_rf(categorical_features, numeric_features, **params):
    prep = ColumnTransformer([
        ('cat', OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1,
                               dtype=np.float32), categorical_features),
        ('num', SimpleImputer(strategy='median'), numeric_features),
    ], remainder='drop')
    return Pipeline([('preprocessor', prep),
                     ('model', RandomForestRegressor(**{**PARAMS, **params}))])


def load_target(target):
    from src import evaluate
    df = pd.read_parquet(PROCESSED / f'features_{VERSION}_{target}.parquet')
    assert set(df.target.unique()) == {target}
    assert set(df.feature_version.unique()) == {VERSION}
    df = df[df.actual.notna()].reset_index(drop=True)
    history = evaluate.load_data(pd.read_parquet(PROCESSED / 'evaluation_rows_v1.parquet',
                                               filters=[('target', '==', target)]))
    return df, history


def run_fold(df, history, split, cat, num, params=None):
    from src import evaluate
    fold, ti, vi = split
    settings = {**PARAMS, **(params or {})}
    model = build_rf(cat, num, **settings)
    xtr = df.iloc[ti][cat + num]
    ytr = df.iloc[ti].y.to_numpy(dtype=np.float32)
    xva = df.iloc[vi][cat + num]
    assert xtr[num].notna().any().all()
    tracemalloc.start()
    try:
        start = time.perf_counter()
        model.fit(xtr, ytr)
        fit_seconds = time.perf_counter() - start
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    start = time.perf_counter()
    pred = model.predict(xva)
    predict_seconds = time.perf_counter() - start
    train, val = df.iloc[ti][EVAL_COLS], df.iloc[vi][EVAL_COLS]
    prepared = evaluate.prepare_fold(train, val, fold, history=history)
    scores = evaluate.score_prepared([prepared], [pred], mode='quick')['scores'].assign(
        n_train=len(ti), fit_seconds=fit_seconds, predict_seconds=predict_seconds,
        peak_memory_mb=peak / 1024**2, **settings)
    batch = evaluate.prediction_batch(val, pred, fold)
    return scores, batch, model


def run(target, mode, out, with_other=True):
    from src import evaluate
    out.mkdir(parents=True, exist_ok=True)
    df, history = load_target(target)
    cat, num = feature_lists(df, target, with_other)
    splits = [evaluate.final_test_split(df)] if mode == 'test' else evaluate.validation_splits(df)
    runs, predictions = [], []
    for split in splits:
        scores, batch, model = run_fold(df, history, split, cat, num)
        runs.append(scores)
        predictions.append(batch)
    pred = pd.concat(predictions, ignore_index=True)
    pd.concat(runs, ignore_index=True).to_csv(out / f'{mode}_runs.csv', index=False)
    pred.to_parquet(out / f'{mode}_predictions.parquet', index=False)
    result = evaluate.score(pred, data=history)
    result['scores'].to_csv(out / f'{mode}_scores.csv', index=False)
    (out / f'{mode}_metrics.json').write_text(json.dumps({k: json.loads(v.to_json(orient='records')) for k, v in result.items() if isinstance(v, pd.DataFrame)}, indent=2))
    (out / f'settings_{mode}.json').write_text(json.dumps(dict(target=target, feature_version=VERSION, features=cat+num, params=PARAMS, with_other=with_other), indent=2))
    if mode == 'test':
        fig, _ = evaluate.plot_day(pred, day=PLOT_DAY, target=target, fold='test', zones=PLOT_ZONES, data=history)
        fig.savefig(out / 'test_day.png', dpi=150)
        names = model.named_steps['preprocessor'].get_feature_names_out()
        pd.DataFrame({'feature': [x.split('__', 1)[-1] for x in names], 'importance': model.named_steps['model'].feature_importances_}).sort_values('importance', ascending=False).to_csv(out / 'feature_importance.csv', index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=['cv', 'test'], required=True)
    parser.add_argument('--target', default='pickups')
    parser.add_argument('--out', type=Path, required=True, help='New output directory, separate from saved experiments')
    parser.add_argument('--own-only', action='store_true')
    args = parser.parse_args()
    run(args.target, args.mode, args.out, not args.own_only)


if __name__ == '__main__':
    main()
