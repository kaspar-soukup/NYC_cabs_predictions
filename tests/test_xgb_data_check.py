"""The file-by-file data comparison (src/models/xgb_data_check.py) on small synthetic tables."""
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from src.models import xgb_data_check as check

NAME = "features_v1_pickups"


def table():
    """Three zones, eight hours; a float column with two missing cells, as the lag columns have."""
    hours = pd.date_range("2023-11-05 03:00", periods=8, freq="h", tz="UTC")
    df = pd.MultiIndex.from_product([hours, (1, 2, 3)], names=["hour_utc", "zone_id"]).to_frame(index=False)
    rng = np.random.default_rng(0)
    df["zone_id"] = df.zone_id.astype("int32")
    df["borough"] = np.where(df.zone_id == 1, "Bronx", "Queens")
    df["y_lag_1"] = rng.normal(3, 1, len(df)).astype("float32")
    df.loc[[4, 9], "y_lag_1"] = np.nan
    df["wx_temp_c"] = rng.normal(10, 5, len(df))
    df["is_holiday"] = (df.zone_id == 2).astype("int8")
    df["target"], df["feature_version"] = "pickups", "v1"
    return df


def write(folder, df, text=pa.large_string(), name=NAME):
    """Write `df` with every text column stored as the Arrow type `text`."""
    folder.mkdir(exist_ok=True)
    arrow = pa.Table.from_pandas(df, preserve_index=False)
    for i, field in enumerate(arrow.schema):
        if pa.types.is_string(field.type) or pa.types.is_large_string(field.type):
            arrow = arrow.set_column(i, field.name, arrow.column(i).cast(text))
    pq.write_table(arrow, folder / f"{name}.parquet")
    return folder


def report(tmp_path, theirs, **options):
    ours = write(tmp_path / "ours", table())
    result = check.compare(ours, write(tmp_path / "theirs", theirs, **options), files=[NAME])
    return result[result.column == check.FILE_ROW].iloc[0], result[result.column != check.FILE_ROW].set_index("column")


def test_same_content_in_another_row_order_and_text_type_is_identical(tmp_path):
    shuffled = table().sample(frac=1, random_state=1).reset_index(drop=True)
    file, columns = report(tmp_path, shuffled, text=pa.string())
    assert file.verdict == "identical" and file.rows_ours == file.rows_theirs == 24
    assert file.same_column_names and file.same_column_order and not file.same_row_order
    assert file.keys_only_ours == file.keys_only_theirs == 0
    assert file.duplicate_keys_ours == file.duplicate_keys_theirs == 0
    assert file.feature_version_ours == file.feature_version_theirs == "v1"
    assert (columns.verdict == "identical").all() and len(columns) == 8
    # The stored text type is reported, and is not a difference in content.
    assert set(file.columns_with_other_dtype.split()) == {"borough", "target", "feature_version"}
    assert columns.loc["y_lag_1", "nulls_ours"] == columns.loc["y_lag_1", "nulls_theirs"] == 2
    assert columns.loc["y_lag_1", "null_position_mismatches"] == 0 and columns.loc["y_lag_1", "max_abs_diff"] == 0


def test_rounding_sized_difference_is_within_tolerance_and_a_larger_one_differs(tmp_path):
    theirs = table()
    theirs.loc[5, "wx_temp_c"] += 1e-12
    file, columns = report(tmp_path, theirs)
    row = columns.loc["wx_temp_c"]
    assert file.verdict == row.verdict == "within tolerance"
    assert row.rows_different == 1 and row.rows_over_tolerance == 0 and 0 < row.max_abs_diff < 1e-11
    assert (columns.drop(index="wx_temp_c").verdict == "identical").all()

    theirs.loc[7, "wx_temp_c"] += 1e-3
    file, columns = report(tmp_path, theirs)
    row = columns.loc["wx_temp_c"]
    assert file.verdict == row.verdict == "differs"
    assert row.rows_different == 2 and row.rows_over_tolerance == 1 and row.max_abs_diff == pytest.approx(1e-3)


def test_missing_value_in_another_place_differs(tmp_path):
    theirs = table()
    theirs.loc[4, "y_lag_1"], theirs.loc[5, "y_lag_1"] = theirs.loc[5, "y_lag_1"], np.nan
    file, columns = report(tmp_path, theirs)
    row = columns.loc["y_lag_1"]
    # Same number of missing values on both sides, in different rows.
    assert row.nulls_ours == row.nulls_theirs == 2 and row.null_position_mismatches == 2
    assert file.verdict == row.verdict == "differs"


def test_missing_and_duplicate_keys_are_counted(tmp_path):
    file, columns = report(tmp_path, table().drop(index=[3, 11]).reset_index(drop=True))
    assert file.verdict == "differs" and file.rows_theirs == 22
    assert file.keys_only_ours == 2 and file.keys_only_theirs == 0
    assert (columns.verdict == "identical").all()  # the rows both files have are equal

    doubled = pd.concat([table(), table().iloc[[6]]], ignore_index=True)
    file, columns = report(tmp_path, doubled)
    assert file.verdict == "differs" and file.duplicate_keys_theirs == 1 and file.duplicate_keys_ours == 0
    assert file.keys_only_ours == file.keys_only_theirs == 0
    assert (columns.verdict == "differs").all()  # no one-to-one row match, so nothing is called equal


def test_changed_text_missing_column_and_missing_file(tmp_path):
    theirs = table().drop(columns="is_holiday")
    theirs.loc[0, "borough"] = "Brooklyn"
    theirs["feature_version"] = "v2"
    file, columns = report(tmp_path, theirs)
    assert file.verdict == "differs" and not file.same_column_names
    assert file.columns_ours == 8 and file.columns_theirs == 7
    assert columns.loc["borough", "rows_different"] == 1 and columns.loc["feature_version", "rows_different"] == 24
    assert columns.loc["is_holiday", "verdict"] == "differs" and pd.isna(columns.loc["is_holiday", "position_theirs"])
    assert (file.feature_version_ours, file.feature_version_theirs) == ("v1", "v2")

    result = check.compare(tmp_path / "ours", tmp_path / "theirs", files=["evaluation_rows_v1"])
    assert result.verdict.tolist() == ["missing in one folder"]


def test_command_writes_one_row_per_file_and_per_column(tmp_path):
    ours, theirs = write(tmp_path / "ours", table()), write(tmp_path / "theirs", table(), text=pa.string())
    out = tmp_path / "reports" / "data_check.csv"
    check.main(["--ours", str(ours), "--theirs", str(theirs), "--out", str(out), "--files", NAME])
    result = pd.read_csv(out)
    assert len(result) == 1 + 8 and result.column.iloc[0] == check.FILE_ROW
    assert (result.verdict == "identical").all() and (result.tolerance == check.TOLERANCE).all()
    assert result.checked_on.nunique() == 1 and {"max_abs_diff", "rows_over_tolerance", "ours", "theirs"} <= set(result)
