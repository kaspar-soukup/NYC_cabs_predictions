import numpy as np
import pandas as pd
from src.models.random_forest import build_rf, feature_lists, PARAMS


def training_data():
    return pd.DataFrame({'zone_id': [1, 2, 1, 2], 'lag': [1., 3., np.nan, 5.]})


def test_locked_parameters():
    model = build_rf(['zone_id'], ['lag']).named_steps['model']
    assert all(model.get_params()[k] == v for k, v in PARAMS.items())


def test_training_only_median_and_unseen_category():
    model = build_rf(['zone_id'], ['lag'], n_estimators=2, min_samples_leaf=1)
    model.fit(training_data(), np.array([1., 2., 3., 4.]))
    prep = model.named_steps['preprocessor']
    unseen = pd.DataFrame({'zone_id': [9, 1], 'lag': [np.nan, 999.]})
    np.testing.assert_allclose(prep.transform(unseen), [[-1, 3], [0, 999]])
    assert prep.named_transformers_['num'].statistics_[0] == 3
    assert np.isfinite(model.predict(unseen)).all()


def test_feature_selection():
    df = pd.DataFrame(columns=['zone_id', 'borough', 'hour_of_week', 'month', 'actual', 'y', 'target', 'hour_utc', 'feature_version', 'y_lag_1', 'other_lag_1', 'dropoffs_lag_1', 'duration_min_lag_1'])
    cat, own = feature_lists(df, 'pickups_yellow', False)
    _, other = feature_lists(df, 'pickups_yellow', True)
    assert len(cat) == 4
    assert own == ['y_lag_1']
    assert other == ['y_lag_1', 'other_lag_1']


def test_prediction_format():
    from src import evaluate
    rows = pd.DataFrame({'target': ['pickups'] * 2, 'hour_utc': pd.date_range('2024-01-01', periods=2, freq='h', tz='UTC'), 'zone_id': [1, 2]})
    pred = evaluate.prediction_batch(rows, np.array([0.1, 0.2]), 'test')
    assert list(pred.columns) == ['target', 'fold', 'hour_utc', 'zone_id', 'y_pred_log']
    assert pred.fold.eq('test').all()
    np.testing.assert_allclose(pred.y_pred_log, [0.1, 0.2])
