"""Additional RF experiments and shared-evaluator diagnostics."""
import argparse
from pathlib import Path
import pandas as pd
from src.models import random_forest as rf


def plot_day(out=None):
    from src import evaluate
    base = rf.ROOT / 'reports/random_forest'
    pred = pd.read_parquet(base / 'remaining_depth20/pickups/combined/test/predictions.parquet')
    history = pd.read_parquet(rf.PROCESSED / 'evaluation_rows_v1.parquet', filters=[('target', '==', 'pickups')])
    fig, _ = evaluate.plot_day(pred, day=rf.PLOT_DAY, target='pickups', fold='test', zones=rf.PLOT_ZONES, data=history)
    path = out or base / 'pickups/test_day.png'
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    print(path)


def learning_curve(out):
    from src import evaluate
    df, history = rf.load_target('pickups')
    cat, num = rf.feature_lists(df)
    _, train, val = list(evaluate.validation_splits(df))[-1]
    local = df.hour_utc.dt.tz_convert('America/New_York')
    out.mkdir(parents=True, exist_ok=True)
    runs = []
    for months, start in [(1, '2023-10-01'), (3, '2023-08-01'), (6, '2023-05-01'), (10, '2023-01-01')]:
        ti = train[(local.iloc[train] >= pd.Timestamp(start, tz='America/New_York')).to_numpy()]
        scores, pred, _ = rf.run_fold(df, history, ('5', ti, val), cat, num)
        runs.append(scores.assign(train_months=months, train_start=start))
        pred.to_parquet(out / f'rf_size_{months}m_predictions.parquet', index=False)
    pd.concat(runs, ignore_index=True).to_csv(out / 'learning_curve.csv', index=False)


def cross_service(out):
    for target in ['pickups_yellow', 'pickups_fhvhv']:
        for setting in ['own_only', 'with_other']:
            rf.run(target, 'cv', out / target / setting, setting == 'with_other')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['plot-day', 'learning-curve', 'cross-service'])
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    if args.command == 'plot-day':
        plot_day(args.out)
    elif args.out is None:
        parser.error('--out is required for new experiments')
    elif args.command == 'learning-curve':
        learning_curve(args.out)
    else:
        cross_service(args.out)


if __name__ == '__main__':
    main()
