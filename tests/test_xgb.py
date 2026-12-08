"""XGBoost model code on a small synthetic table (no project data needed)."""
import json

import numpy as np
import pandas as pd
import pytest

from src import evaluate
from src.models import xgb

V1_COLUMNS = ["hour_utc", "zone_id", "borough", "hour", "dow", "hour_of_week", "month", "is_holiday",
              "y_lag_1", "y_momentum", "y_ratio_1_24", "dropoffs_lag_1", "duration_min_lag_1", "nbr_lag_1",
              "wx_temp_c", "wx_precip_log", "other_lag_1", "other_roll_24", "target", "actual", "y", "feature_version"]


def table(zones=(1, 2, 3, 4), seed=0):
    """Four zones, one row every 6 hours from late December 2022 through November 2023."""
    hours = pd.date_range("2022-12-25 00:00", "2023-11-30 23:00", freq="6h", tz="UTC")
    df = pd.MultiIndex.from_product([zones, hours], names=["zone_id", "hour_utc"]).to_frame(index=False)
    rng = np.random.default_rng(seed)
    local = df.hour_utc.dt.tz_convert("America/New_York")
    df["borough"] = np.where(df.zone_id <= 2, "Manhattan", "Queens")
    df["hour"] = local.dt.hour.astype("int8")
    df["dow"] = local.dt.day_of_week.astype("int8")
    df["month"] = local.dt.month.astype("int8")
    df["actual"] = rng.poisson(20 + 10 * np.sin(2 * np.pi * df.hour / 24) + 5 * df.zone_id).astype("float64")
    df["y"] = np.log1p(df.actual).astype("float32")
    df["y_lag_1"] = df.groupby("zone_id").y.shift(1)
    df["wx_temp_c"] = rng.normal(12, 8, len(df)).astype("float32")
    df["target"] = "pickups"
    df["feature_version"] = "v1"
    return df


def config(trees=8, **params):
    return {"name": "test", "params": {**xgb.DEFAULT_PARAMS, **params}, "n_estimators": trees, "seed": 0, "threads": 1}


def test_features_leave_out_keys_labels_and_month():
    cols = xgb.feature_columns(V1_COLUMNS, "pickups")
    assert not set(cols) & {"hour_utc", "target", "actual", "y", "feature_version", "month"}
    assert {"zone_id", "borough", "hour", "dow", "y_momentum", "y_ratio_1_24", "dropoffs_lag_1"} <= set(cols)
    assert "month" in xgb.feature_columns(V1_COLUMNS, "pickups", month=True)
    assert not [c for c in xgb.feature_columns(V1_COLUMNS, "pickups", weather=False) if c.startswith("wx_")]


def test_single_service_settings_differ_only_by_other_service_columns():
    own = xgb.feature_columns(V1_COLUMNS, "pickups_yellow", other_service=False)
    both = xgb.feature_columns(V1_COLUMNS, "pickups_yellow")
    assert set(both) - set(own) == {"other_lag_1", "other_roll_24"} and set(own) <= set(both)
    # Drop-offs and durations mix all services in v1: out of both single-service settings.
    assert not [c for c in both if c.startswith(("dropoffs_", "duration_"))]


def test_encoder_learns_categories_from_training_rows_only():
    train = pd.DataFrame({"zone_id": [3, 1, 2, 1], "borough": ["Queens", "Bronx", "Queens", "Bronx"], "x": 1.0})
    new = pd.DataFrame({"zone_id": [2, 9, 1], "borough": ["Staten Island", "Bronx", "Queens"], "x": 1.0})
    encoder = xgb.CategoryEncoder().fit(train)
    assert encoder.categories_ == {"zone_id": [1, 2, 3], "borough": ["Bronx", "Queens"]}
    a, b = encoder.transform(train), encoder.transform(new)
    assert list(a.zone_id.cat.categories) == list(b.zone_id.cat.categories) == [1, 2, 3]
    assert a.zone_id.cat.codes.tolist() == [2, 0, 1, 0]
    assert b.zone_id.cat.codes.tolist() == [1, -1, 0]      # zone 9 was never seen: missing
    assert b.borough.cat.codes.tolist() == [-1, 0, 1]      # so was Staten Island
    assert train.zone_id.dtype != "category"               # the input frame is left alone


def test_written_defaults_are_the_library_defaults():
    df = table()
    X = xgb.CategoryEncoder().fit(df).transform(df[["zone_id", "borough", "hour", "y_lag_1"]])
    import xgboost
    model = xgboost.XGBRegressor(objective="reg:squarederror", tree_method="hist", enable_categorical=True, n_jobs=1)
    model.fit(X, df.y)
    booster = model.get_booster()
    assert booster.num_boosted_rounds() == xgb.DEFAULT_TREES
    used = json.loads(booster.save_config())["learner"]["gradient_booster"]["tree_train_param"]
    for name, value in xgb.DEFAULT_PARAMS.items():
        assert float(used[name]) == pytest.approx(value), name


def test_first_k_trees_equal_a_model_stopped_after_k_rounds():
    df = table()
    features = ["zone_id", "borough", "hour", "dow", "y_lag_1", "wx_temp_c"]
    fold, train, test = next(iter(evaluate.validation_splits(df)))
    long = xgb.fit_split(df, features, train, test, config(8, subsample=0.7, colsample_bytree=0.7), checkpoints=[3])
    short = xgb.fit_split(df, features, train, test, config(3, subsample=0.7, colsample_bytree=0.7))
    np.testing.assert_allclose(long["at"][3], short["pred"], rtol=0, atol=1e-6)
    assert len(long["pred"]) == len(test) and np.isfinite(long["pred"]).all()
    assert not np.allclose(long["pred"], short["pred"])


def test_unseen_category_and_missing_lag_still_get_finite_predictions():
    df = table()
    features = ["zone_id", "borough", "hour", "y_lag_1"]
    fold, train, test = next(iter(evaluate.validation_splits(df)))
    train = train[df.zone_id.to_numpy()[train] != 4]        # zone 4 only appears at prediction time
    df.loc[df.index[test[:5]], "y_lag_1"] = np.nan
    result = xgb.fit_split(df, features, train, test, config(5))
    assert 4 not in result["encoder"].categories_["zone_id"]
    assert np.isfinite(result["pred"]).all()


def cv_run(df, trees=5):
    """Five folds on the synthetic table: prediction batches, prepared folds, and the counts in prediction order."""
    features = ["zone_id", "borough", "hour", "dow", "y_lag_1", "wx_temp_c"]
    batches, prepared, actual = [], [], []
    for fold, train, test in evaluate.validation_splits(df):
        xgb.check_split(df, train, test, fold)
        result = xgb.fit_split(df, features, train, test, config(trees))
        batches.append(evaluate.prediction_batch(df.iloc[test], result["pred"], fold))
        prepared.append(xgb.prepare(df, train, test, fold, df))
        actual.append(df.actual.to_numpy()[test])
    return batches, prepared, np.concatenate(actual)


def test_fast_pooled_rmse_matches_the_shared_evaluator():
    df = table()
    batches, prepared, actual = cv_run(df)
    predictions = pd.concat(batches, ignore_index=True)
    xgb.check_predictions(predictions)
    xgb.check_coverage(predictions, actual, df)
    scores = evaluate.score_prepared(prepared, [b.y_pred_log.to_numpy() for b in batches], mode="full")["scores"]
    pooled = scores[(scores.fold == "pooled") & (scores.population == "all") & (scores.model == "model")].iloc[0]
    fast = np.sqrt(xgb.squared_error_sum(actual, predictions.y_pred_log) / len(predictions))
    assert fast == pytest.approx(pooled.rmse, rel=1e-12)
    row = xgb.summary_row("test", scores)
    assert row["pooled_rmse"] == pooled.rmse and row["n"] == len(predictions)
    assert row["common_n"] + row["common_excluded"] == row["n"]


def test_prepared_scoring_gives_the_tables_of_key_matched_scoring():
    """The team's two scoring paths agree on every table this model stores."""
    from src.models import xgb_extras
    df = table()
    batches, prepared, _ = cv_run(df)
    new = evaluate.score_prepared(prepared, [b.y_pred_log.to_numpy() for b in batches], mode="full")
    old = evaluate.score(pd.concat(batches, ignore_index=True), data=df)
    for key, keys in xgb_extras.SCORE_KEYS.items():
        rows, absolute, relative = xgb_extras.table_gap(new[key], old[key], keys)
        assert rows == len(new[key]) == len(old[key]) and relative < 1e-12, key
    # A changed value and a missing row are both reported (differences are relative to the stored value).
    worse = old["scores"].assign(rmse=old["scores"].rmse * 1.01)
    assert xgb_extras.table_gap(new["scores"], worse, xgb_extras.SCORE_KEYS["scores"])[2] == pytest.approx(0.01 / 1.01)
    with pytest.raises(ValueError):
        xgb_extras.table_gap(new["scores"], old["scores"].iloc[1:], xgb_extras.SCORE_KEYS["scores"])
    # Re-scored tables replace stored ones only when they are the same numbers.
    gaps = xgb_extras.table_gaps(new, old, xgb_extras.RESCORE_TOLERANCE)
    assert set(gaps) == set(xgb_extras.SCORE_KEYS) and max(relative for _, _, relative in gaps.values()) < 1e-12
    with pytest.raises(ValueError):
        xgb_extras.table_gaps(new, {**old, "scores": worse}, xgb_extras.RESCORE_TOLERANCE)
    assert xgb_extras.table_gaps(new, {**old, "scores": worse})["scores"][2] > 0.009  # without a tolerance: reported only


def test_coverage_check_catches_what_prepared_scoring_would_not():
    from src.models import xgb_extras
    df = table()
    batches, prepared, actual = cv_run(df)
    predictions = pd.concat(batches, ignore_index=True)
    with pytest.raises(ValueError):  # a prediction row is missing
        xgb.check_coverage(predictions.iloc[1:], actual[1:], df)
    extra = predictions.iloc[[0]].assign(zone_id=99)
    with pytest.raises(ValueError):  # a zone-hour that is not in the shared data
        xgb.check_coverage(pd.concat([predictions, extra], ignore_index=True), np.append(actual, 1.0), df)
    with pytest.raises(ValueError):  # the model's table carries other counts than the shared data
        xgb.check_coverage(predictions, actual + 1.0, df)
    # Saved predictions are only scored again in the order of the split rows.
    fold, _, test = next(iter(evaluate.validation_splits(df)))
    rows = df.iloc[test]
    np.testing.assert_array_equal(xgb_extras.ordered_predictions(predictions, rows, fold), batches[0].y_pred_log)
    with pytest.raises(ValueError):
        xgb_extras.ordered_predictions(predictions, rows.iloc[::-1], fold)
    with pytest.raises(ValueError):
        xgb_extras.ordered_predictions(predictions, rows.iloc[1:], fold)


def test_final_tables_come_from_the_json_report_or_the_older_csv_files(tmp_path):
    df = table()
    batches, prepared, _ = cv_run(df)
    tables = evaluate.score_prepared(prepared[:1], [batches[0].y_pred_log.to_numpy()], mode="full")
    assert xgb.final_scores_file(tmp_path) is None
    with pytest.raises(FileNotFoundError):
        xgb.final_tables(tmp_path)
    for key in ("scores", *xgb.DIAGNOSTICS):  # the layout of runs made before the JSON report
        tables[key].to_csv(tmp_path / f"test_{key}_old.csv", index=False)
    old = xgb.final_tables(tmp_path, "_old")
    assert xgb.final_scores_file(tmp_path, "_old").name == "test_scores_old.csv" and set(old) == {"scores", *xgb.DIAGNOSTICS}
    xgb.write_metrics(tmp_path / "test_metrics.json", tables)
    new = xgb.final_tables(tmp_path)
    assert xgb.final_scores_file(tmp_path).name == "test_metrics.json"
    assert "rows" not in new and {"scores", "zone", "zone_summary", "zone_best", "zone_worst", *xgb.DIAGNOSTICS} == set(new)
    for key in ("scores", *xgb.DIAGNOSTICS):
        numeric = tables[key].select_dtypes("number").columns
        np.testing.assert_allclose(new[key][numeric], tables[key][numeric], rtol=1e-12)
        np.testing.assert_allclose(old[key][numeric], tables[key][numeric], rtol=1e-12)
    assert new["scores"].fold.tolist() == tables["scores"].fold.tolist() == ["1", "1", "1"]


def gap_table(tagged=False):
    """Three zones, hourly, hour-major like the real table; hours 9 and 10 have no count in any zone.

    With `tagged`, every count names its own hour and zone (100 x hour number + zone), so a lag
    value shows where it was read from.
    """
    hours = pd.date_range("2023-11-04 20:00", periods=40, freq="h", tz="UTC")
    df = pd.MultiIndex.from_product([hours, (1, 2, 3)], names=["hour_utc", "zone_id"]).to_frame(index=False)
    rng = np.random.default_rng(1)
    gap = df.hour_utc.isin(hours[9:11]).to_numpy()
    df["borough"] = "Manhattan"
    counts = rng.poisson(30, len(df)).astype("float64")
    if tagged:
        counts = 100.0 * pd.factorize(df.hour_utc)[0] + df.zone_id.to_numpy()
    df["actual"] = np.where(gap, np.nan, counts)
    df["y"] = np.log1p(df.actual).astype("float32")
    y = df.groupby("zone_id").y
    df["y_lag_1"], df["y_lag_2"], df["y_lag_24"] = y.shift(1), y.shift(2), y.shift(24)
    df["y_roll_24"] = y.transform(lambda s: s.shift(1).rolling(24, min_periods=1).mean())
    df["y_momentum"] = df.y_lag_1 - df.y_lag_2
    df["y_ratio_1_24"] = df.y_lag_1 - df.y_roll_24
    # Trip duration: no value on the two hours without counts, and none for zone 2 at hour 8 (no trips).
    duration = np.where(gap | ((df.zone_id == 2) & (df.hour_utc == hours[8])), np.nan, rng.uniform(5, 30, len(df)))
    df["duration"] = duration
    df["duration_min_lag_1"] = df.groupby("zone_id").duration.shift(1).astype("float32")
    df["wx_temp_c"] = np.float32(10.0)
    df["target"], df["feature_version"] = "pickups", "v1"
    return df.drop(columns="duration"), hours, pd.Series(duration, index=df.index)


def test_lags_on_hours_without_counts_take_the_last_observed_value():
    raw, hours, duration = gap_table()
    filled, replaced = xgb.carry_over_gaps(raw.copy())
    assert (filled[["hour_utc", "zone_id"]].to_numpy() == raw[["hour_utc", "zone_id"]].to_numpy()).all()

    def at(frame, k, column):
        return frame[frame.hour_utc == hours[k]].set_index("zone_id")[column]

    last = at(raw, 8, "y")  # the last hour with counts before the two empty ones
    for hour, column in ((11, "y_lag_1"), (11, "y_lag_2"), (12, "y_lag_2"), (33, "y_lag_24"), (34, "y_lag_24")):
        assert at(raw, hour, column).isna().all()
        np.testing.assert_array_equal(at(filled, hour, column), last)
    np.testing.assert_array_equal(at(filled, 12, "y_lag_1"), at(raw, 11, "y"))  # an observed lag is kept
    # The difference columns follow their filled parts.
    np.testing.assert_array_equal(at(filled, 11, "y_momentum"), 0)
    np.testing.assert_allclose(at(filled, 12, "y_momentum"), at(raw, 11, "y") - last, atol=1e-6)
    np.testing.assert_allclose(at(filled, 11, "y_ratio_1_24"), last - at(raw, 11, "y_roll_24"), atol=1e-6)
    # Duration one hour after the empty hours: the hour-8 value, which zone 2 does not have.
    carried = at(filled, 11, "duration_min_lag_1")
    assert np.isnan(carried[2]) and carried[1] == np.float32(duration[(raw.zone_id == 1) & (raw.hour_utc == hours[8])].iloc[0])
    assert replaced["y_lag_1"] == 6 and replaced["duration_min_lag_1"] == 4  # 2 hours x 3 zones, minus zone 2


def test_carry_over_leaves_every_other_value_alone():
    raw, hours, _ = gap_table()
    filled, _ = xgb.carry_over_gaps(raw.copy())
    touched = raw.hour_utc.isin(hours[[10, 11, 12, 33, 34]])
    pd.testing.assert_frame_equal(filled[~touched], raw[~touched])
    # Missing in one zone only (no trips at hour 8): still missing at hour 9.
    quiet = (raw.zone_id == 2) & (raw.hour_utc == hours[9])
    assert np.isnan(filled.loc[quiet, "duration_min_lag_1"]).all()
    # The start of the history has nothing to copy from; labels are never filled.
    assert filled.loc[raw.hour_utc == hours[0], "y_lag_1"].isna().all()
    assert filled.loc[raw.hour_utc.isin(hours[:24]), "y_lag_24"].isna().all()
    assert filled.loc[raw.hour_utc.isin(hours[9:11]), ["actual", "y"]].isna().all().all()
    # Nothing is left missing in every zone except where no earlier value exists.
    later = filled[filled.hour_utc >= hours[25]]
    assert not later.groupby("hour_utc")[["y_lag_1", "y_lag_2", "y_lag_24", "y_momentum"]].agg(lambda s: s.isna().all()).any().any()


GAP_INPUTS = ["y_lag_1", "y_lag_2", "y_lag_24", "y_roll_24", "y_momentum", "y_ratio_1_24", "duration_min_lag_1", "wx_temp_c"]


def slow_carry_over(raw, column):
    """The rule for one input that is not a difference column, written as plain loops.

    At an hour where the input is missing in every zone, each zone takes its own value from the
    latest earlier hour at which the input is not missing in every zone; if there is no such hour
    it stays missing. Returns the filled values (hours x zones) and, for every filled hour, how
    many hours back its values were read.
    """
    wide = raw.pivot(index="hour_utc", columns="zone_id", values=column).sort_index()
    gap = wide.isna().all(axis=1).to_numpy()
    filled, back = wide.copy(), {}
    for i in np.flatnonzero(gap):
        earlier = [j for j in range(i) if not gap[j]]
        if earlier:
            filled.iloc[i] = wide.iloc[earlier[-1]].to_numpy()
            back[wide.index[i]] = i - earlier[-1]
    return filled, back


def test_carry_over_copies_the_same_zone_s_value_from_an_earlier_hour():
    raw, hours, _ = gap_table()
    filled, _ = xgb.carry_over_gaps(raw.copy())
    read_back = {}
    for column in (c for c in GAP_INPUTS if c not in xgb.DERIVED):
        expected, back = slow_carry_over(raw, column)
        got = filled.pivot(index="hour_utc", columns="zone_id", values=column).sort_index()
        pd.testing.assert_frame_equal(got, expected)
        assert all(k >= 1 for k in back.values())  # never the row's own hour or a later one
        read_back[column] = {int((hour - hours[0]) / pd.Timedelta(hours=1)): k for hour, k in back.items()}
    # The hours after the two without counts read one, two or three hours back, and nothing else is filled.
    assert read_back["y_lag_1"] == {10: 1, 11: 2} and read_back["y_lag_2"] == {11: 1, 12: 2}
    assert read_back["y_lag_24"] == {33: 1, 34: 2} and read_back["duration_min_lag_1"] == {10: 1, 11: 2}
    assert read_back["y_roll_24"] == {} and read_back["wx_temp_c"] == {}
    # The two difference columns are recomputed from their filled parts where they were missing everywhere.
    for column, (a, b) in xgb.DERIVED.items():
        gap = raw.groupby("hour_utc")[column].transform(lambda s: s.isna().all()).to_numpy()
        assert gap.any()
        np.testing.assert_array_equal(filled[column].to_numpy(), np.where(gap, filled[a] - filled[b], raw[column]))


def test_filled_lags_are_counts_from_before_the_hours_without_counts():
    """Each filled lag is the same zone's count of hour 8, the last hour before the two empty ones."""
    raw, hours, _ = gap_table(tagged=True)
    filled, _ = xgb.carry_over_gaps(raw.copy())
    hour_number = pd.Series(np.arange(len(hours)), index=hours)
    checked = 0
    for column, lag in (("y_lag_1", 1), ("y_lag_2", 2), ("y_lag_24", 24)):
        rows = filled[raw[column].isna() & filled[column].notna()]
        count = np.rint(np.expm1(rows[column].to_numpy(dtype=np.float64))).astype(int)
        read_hour, read_zone = count // 100, count % 100
        row_hour = rows.hour_utc.map(hour_number).to_numpy()
        assert (read_zone == rows.zone_id.to_numpy()).all()   # the zone's own count
        assert (read_hour == 8).all()                         # observed before the hours without counts
        assert (read_hour < row_hour - lag).all()             # older than the count the lag itself points at
        checked += len(rows)
    assert checked == 3 * (2 + 2 + 2)  # per zone: lag 1 at hours 10-11, lag 2 at 11-12, lag 24 at 33-34
    # A lag that was observed is never replaced, e.g. hour 12 still reads the count of hour 11.
    kept = filled[filled.hour_utc == hours[12]]
    assert (np.rint(np.expm1(kept.y_lag_1.to_numpy(dtype=np.float64))) // 100 == 11).all()


def test_carry_over_is_unchanged_by_anything_later():
    """No look-ahead: the values up to any hour are the same whatever the later rows hold."""
    raw, hours, _ = gap_table()
    full, _ = xgb.carry_over_gaps(raw.copy())
    rng = np.random.default_rng(7)
    for k in range(len(hours)):
        seen = (raw.hour_utc <= hours[k]).to_numpy()
        # The table as it stood at that hour gives the same values ...
        cut, _ = xgb.carry_over_gaps(raw[seen].copy())
        pd.testing.assert_frame_equal(cut, full[seen])
        # ... and so does a table whose later rows hold other values, missing or not.
        other = raw.copy()
        for column in GAP_INPUTS:
            values = other[column].to_numpy().copy()
            values[~seen] = np.where(rng.random((~seen).sum()) < 0.4, np.nan, rng.normal(3, 1, (~seen).sum()))
            other[column] = values
        changed, _ = xgb.carry_over_gaps(other)
        pd.testing.assert_frame_equal(changed[seen], full[seen])
        assert k >= len(hours) - 2 or not changed[~seen].equals(full[~seen])  # the later rows did change


def test_carry_over_reads_no_other_zone_and_ignores_the_row_order():
    raw, hours, _ = gap_table()
    full, _ = xgb.carry_over_gaps(raw.copy())
    rng = np.random.default_rng(11)
    others = (raw.zone_id != 1).to_numpy()
    moved = raw.copy()
    for column in GAP_INPUTS:  # other zones get other values; what is missing stays missing
        values = moved[column].to_numpy().copy()
        present = others & ~np.isnan(values)
        values[present] += rng.normal(5, 1, present.sum())
        moved[column] = values
    out, _ = xgb.carry_over_gaps(moved)
    pd.testing.assert_frame_equal(out[~others], full[~others])
    assert not out.loc[others, "y_lag_1"].equals(full.loc[others, "y_lag_1"])
    shuffled, _ = xgb.carry_over_gaps(raw.sample(frac=1, random_state=3))
    pd.testing.assert_frame_equal(shuffled.sort_index(), full)


def test_sweep_moves_one_setting_away_from_a_control():
    from src.models import xgb_tune
    grid = xgb_tune.sweep_grid()
    labels = [xgb_tune.cid(c) for c in grid]
    assert len(set(labels)) == len(labels) and labels[0] == "lr0.3_d6_mcw1_ss1_cs1_a0_l1"
    assert {p: grid[0][p] for p in xgb_tune.PARAMS} == xgb.DEFAULT_PARAMS and xgb_tune.DEEP["max_depth"] == 10
    for c in grid:
        moved = [sum(c[p] != control[p] for p in xgb_tune.PARAMS) for control in xgb_tune.CONTROLS.values()]
        assert min(moved) <= 1, xgb_tune.cid(c)
    # Lower learning rates and shallower trees get more trees.
    assert xgb_tune.budget(xgb.DEFAULT_PARAMS) == 800
    assert xgb_tune.budget({**xgb.DEFAULT_PARAMS, "learning_rate": 0.1}) == 2400
    assert xgb_tune.budget({**xgb.DEFAULT_PARAMS, "max_depth": 10}) == 300
    assert xgb_tune.cid(xgb_tune.candidate(seed=3)).endswith("_s3")
    assert xgb_tune.tree_counts(120) == [10, 25, 50, 75, 100, 120]


def test_tuning_tables_pool_squared_errors_over_all_rows():
    from src.models import xgb_tune
    a, b = xgb_tune.candidate(), xgb_tune.candidate(max_depth=4)
    rows = []
    for c, sse_at in ((a, {50: 400.0, 100: 100.0}), (b, {50: 900.0, 100: 1600.0})):
        for fold in "12345":
            for trees, sse in sse_at.items():
                rows.append({"grid": "sweep", "candidate": xgb_tune.cid(c), "fold": fold, "trees": trees,
                             "n": 100 * int(fold), "sse": sse * int(fold), "sae": 10.0, "sse_log": 1.0,
                             "n_train": 1000, "max_trees": 100, "fit_seconds": 2.0,
                             **{p: c[p] for p in xgb_tune.PARAMS}, "seed": 0, "threads": 1})
    runs = pd.DataFrame(rows)
    a, b = xgb_tune.cid(a), xgb_tune.cid(b)
    pooled = xgb_tune.pooled_table(runs, xgb_tune.ALL_FOLDS)
    first = pooled[(pooled.candidate == a) & (pooled.trees == 100)].iloc[0]
    assert first.folds == "1+2+3+4+5" and first.n == 1500 and first.pooled_rmse == pytest.approx(1.0)
    best = xgb_tune.best_table(runs, xgb_tune.ALL_FOLDS)
    assert best.candidate.tolist() == [a, b]
    assert best.best_trees.tolist() == [100, 50] and best.fit_seconds.tolist() == [10.0, 10.0]
    # Screening uses only the rows and the fit times of folds 1-3.
    screen = xgb_tune.best_table(runs, xgb_tune.SCREEN_FOLDS)
    assert screen.folds.eq("1+2+3").all() and screen.n.tolist() == [600, 600]
    assert screen.fit_seconds.tolist() == [6.0, 6.0]
    effects = xgb_tune.effects_table(screen)
    depth = effects[(effects.parameter == "max_depth") & (effects.control == "default")].set_index("value")
    assert depth.loc[6, "is_control"] and depth.loc[4, "best_rmse"] == pytest.approx(3.0)
    assert depth.loc[6, "change_vs_control"] == 0 and depth.loc[4, "change_vs_control"] == pytest.approx(2.0)
    # A candidate with a missing fold is screened but never ranked on five folds.
    partial = runs[~((runs.candidate == b) & (runs.fold == "5"))]
    assert xgb_tune.best_table(partial, xgb_tune.ALL_FOLDS).candidate.tolist() == [a]
    assert len(xgb_tune.best_table(partial, xgb_tune.SCREEN_FOLDS)) == 2
    # A tree count that one fold does not have is left out, however good it looks there.
    extra = runs[(runs.candidate == b) & (runs.fold == "1") & (runs.trees == 100)].assign(trees=150, sse=0.0)
    uneven = xgb_tune.pooled_table(pd.concat([runs, extra]), xgb_tune.ALL_FOLDS)
    assert sorted(uneven[uneven.candidate == b].trees) == [50, 100]


def test_split_check_rejects_an_hour_on_both_sides():
    df = table()
    fold, train, test = next(iter(evaluate.validation_splits(df)))
    with pytest.raises(ValueError):
        xgb.check_split(df, np.append(train, test[0]), test[1:], fold)
    with pytest.raises(ValueError):
        xgb.check_predictions(pd.concat([evaluate.prediction_batch(df.iloc[test[:2]], [0.0, 0.0], fold)] * 2))


def test_leaf_values_follow_the_regularised_formula():
    """The report's reading of eta, lambda, alpha and min_child_weight, checked on one small tree.

    With squared error and a starting prediction of 0, a leaf holding rows R has G = -sum(y_R)
    and H = len(R); its value should be -eta * sign(G) * max(|G| - alpha, 0) / (H + lambda).
    """
    import xgboost
    rng = np.random.default_rng(0)
    x = rng.normal(size=200).astype(np.float32)  # the library compares float32 values
    y = 2.0 * (x > 0) + rng.normal(scale=0.1, size=200)
    eta, lam, alpha = 0.5, 3.0, 4.0

    def one_tree(**settings):
        model = xgboost.XGBRegressor(objective="reg:squarederror", tree_method="hist", n_estimators=1, max_depth=1,
                                     learning_rate=eta, base_score=0.0, n_jobs=1, **settings)
        return model.fit(pd.DataFrame({"x": x}), y).get_booster().trees_to_dataframe()

    nodes = one_tree(reg_lambda=lam, reg_alpha=alpha)
    split = np.float32(nodes.loc[nodes.Feature == "x", "Split"].iloc[0])
    leaves = nodes[nodes.Feature == "Leaf"].set_index("Cover").Gain  # for a leaf, "Gain" holds its value
    assert len(leaves) == 2
    for rows in (x < split, x >= split):
        G, H = -y[rows].sum(), int(rows.sum())
        assert leaves.loc[H] == pytest.approx(-eta * np.sign(G) * max(abs(G) - alpha, 0) / (H + lam), rel=1e-5)
    # A child must hold at least min_child_weight rows (Hessian 1 per row): asking for more than
    # the smaller side has removes this split.
    smaller = int(min((x < split).sum(), (x >= split).sum()))
    blocked = one_tree(min_child_weight=smaller + 1)
    assert not ((blocked.Feature == "x") & np.isclose(blocked.Split, split)).any()
    allowed = one_tree(min_child_weight=smaller)
    assert ((allowed.Feature == "x") & np.isclose(allowed.Split, split)).any()
