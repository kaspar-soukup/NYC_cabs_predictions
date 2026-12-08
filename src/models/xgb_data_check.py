"""Compare the local feature and evaluation tables with a second copy of the same files.

Run from the repository root:

    python src/models/xgb_data_check.py --theirs data/congge

For every file that exists in both folders it checks: row count; column names, order and stored
type; whether the keys (target, hour_utc, zone_id) are the same set and free of duplicates; whether
missing values sit in the same places; for each numeric column the largest absolute difference and
the number of rows beyond the tolerance; for every other column the number of rows that differ; and
the feature_version values. Rows are matched on the keys, so a different row order is not a
difference in content (it is reported).

The result goes to reports/xgboost/data_check.csv: one row per file (column "(file)") and one row
per column. The verdict of a row is "identical", "within tolerance" or "differs".

The script reads the files only. It is standalone on purpose (numpy, pandas and pyarrow, nothing
from this repository), so it can be run in isolated mode on files received from someone else:
`python -I src/models/xgb_data_check.py ...`.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

KEYS = ["target", "hour_utc", "zone_id"]
FILES = ["features_v1_pickups", "features_v1_pickups_yellow", "features_v1_pickups_fhvhv", "evaluation_rows_v1"]
TOLERANCE = 1e-9
FILE_ROW = "(file)"


def is_numeric(kind):
    return pa.types.is_floating(kind) or pa.types.is_integer(kind) or pa.types.is_boolean(kind)


def read_column(path, name):
    return pq.read_table(path, columns=[name]).column(0).combine_chunks()


def writer(parquet_file):
    """Library versions recorded in the file footer."""
    meta = parquet_file.schema_arrow.metadata or {}
    pandas_version = json.loads(meta[b"pandas"]).get("pandas_version") if b"pandas" in meta else None
    return f"{parquet_file.metadata.created_by}; pandas {pandas_version}"


def read_keys(path):
    """The key columns as integer arrays: target code (by sorted label), hour (int64) and zone."""
    table = pq.read_table(path, columns=KEYS)
    target = table.column("target").combine_chunks().cast(pa.large_string()).dictionary_encode()
    labels = target.dictionary.to_pylist()
    return {"labels": labels, "target": target.indices.to_numpy(zero_copy_only=False).astype(np.int64),
            "hour_utc": table.column("hour_utc").combine_chunks().cast(pa.int64()).to_numpy(zero_copy_only=False),
            "zone_id": table.column("zone_id").combine_chunks().to_numpy(zero_copy_only=False).astype(np.int64)}


def key_frame(keys, labels):
    """Keys with the target coded against one shared, sorted list of labels."""
    recode = np.array([labels.index(label) for label in keys["labels"]], dtype=np.int64)
    return pd.DataFrame({"target": recode[keys["target"]], "hour_utc": keys["hour_utc"], "zone_id": keys["zone_id"]})


def match_rows(ours, theirs):
    """Key facts, and the positions of the rows that have the same key in both files.

    Returns (facts, positions in ours, positions in theirs); the positions are None when both files
    hold the same keys in the same order, and (None, None) is replaced by empty arrays when
    duplicate keys make a row-by-row comparison meaningless.
    """
    labels = sorted(set(ours["labels"]) | set(theirs["labels"]))
    a, b = key_frame(ours, labels), key_frame(theirs, labels)
    facts = {"duplicate_keys_ours": int(a.duplicated().sum()), "duplicate_keys_theirs": int(b.duplicated().sum())}
    same_order = len(a) == len(b) and bool((a.to_numpy() == b.to_numpy()).all())
    facts["same_row_order"] = same_order
    if same_order:
        facts.update(keys_only_ours=0, keys_only_theirs=0)
        return facts, None, None
    if facts["duplicate_keys_ours"] or facts["duplicate_keys_theirs"]:
        merged = a.drop_duplicates().merge(b.drop_duplicates(), how="outer", indicator=True)
        facts.update(keys_only_ours=int((merged._merge == "left_only").sum()),
                     keys_only_theirs=int((merged._merge == "right_only").sum()))
        empty = np.array([], dtype=np.int64)
        return facts, empty, empty
    merged = a.assign(pos_ours=np.arange(len(a))).merge(b.assign(pos_theirs=np.arange(len(b))),
                                                        how="outer", on=KEYS, indicator=True)
    facts.update(keys_only_ours=int((merged._merge == "left_only").sum()),
                 keys_only_theirs=int((merged._merge == "right_only").sum()))
    both = merged[merged._merge == "both"].sort_values("pos_ours")
    return facts, both.pos_ours.to_numpy(dtype=np.int64), both.pos_theirs.to_numpy(dtype=np.int64)


def take(array, positions):
    return array if positions is None else array.take(pa.array(positions))


def compare_column(ours, theirs, tolerance):
    """Differences between two aligned Arrow arrays of one column."""
    out = {}
    if is_numeric(ours.type) and is_numeric(theirs.type):
        a = ours.cast(pa.float64()).to_numpy(zero_copy_only=False)
        b = theirs.cast(pa.float64()).to_numpy(zero_copy_only=False)
        missing_a, missing_b = np.isnan(a), np.isnan(b)
        both = ~missing_a & ~missing_b
        diff = np.abs(a[both] - b[both])
        out.update(nulls_ours=int(missing_a.sum()), nulls_theirs=int(missing_b.sum()),
                   null_position_mismatches=int((missing_a != missing_b).sum()),
                   max_abs_diff=float(diff.max()) if len(diff) else 0.0,
                   rows_over_tolerance=int((diff > tolerance).sum()), rows_different=int((diff > 0).sum()))
        differs = out["null_position_mismatches"] > 0 or out["rows_over_tolerance"] > 0
        out["verdict"] = "differs" if differs else ("within tolerance" if out["rows_different"] else "identical")
        return out
    if pa.types.is_string(ours.type) or pa.types.is_large_string(ours.type):
        ours, theirs = ours.cast(pa.large_string()), theirs.cast(pa.large_string())
    elif pa.types.is_timestamp(ours.type) and pa.types.is_timestamp(theirs.type):
        ours, theirs = ours.cast(pa.timestamp("ns", tz="UTC")), theirs.cast(pa.timestamp("ns", tz="UTC"))
    missing_a, missing_b = ours.is_null(), theirs.is_null()
    equal = pc.or_(pc.fill_null(pc.equal(ours, theirs), False), pc.and_(missing_a, missing_b))
    out.update(nulls_ours=int(pc.sum(missing_a).as_py() or 0), nulls_theirs=int(pc.sum(missing_b).as_py() or 0),
               null_position_mismatches=int(pc.sum(pc.xor(missing_a, missing_b)).as_py() or 0),
               rows_different=int(pc.sum(pc.invert(equal)).as_py() or 0))
    out["verdict"] = "differs" if out["rows_different"] else "identical"
    return out


def versions(path):
    if "feature_version" not in pq.ParquetFile(path).schema_arrow.names:
        return ""
    return " ".join(sorted(str(v) for v in pc.unique(read_column(path, "feature_version")).to_pylist()))


def compare_file(name, ours_dir, theirs_dir, tolerance):
    """All rows of the report for one file: the file-level row first, then one row per column."""
    ours_path, theirs_path = ours_dir / f"{name}.parquet", theirs_dir / f"{name}.parquet"
    ours, theirs = pq.ParquetFile(ours_path), pq.ParquetFile(theirs_path)
    names_ours, names_theirs = ours.schema_arrow.names, theirs.schema_arrow.names
    types_ours = {f.name: f.type for f in ours.schema_arrow}
    types_theirs = {f.name: f.type for f in theirs.schema_arrow}
    facts, pos_ours, pos_theirs = match_rows(read_keys(ours_path), read_keys(theirs_path))
    comparable = pos_ours is None or len(pos_ours) > 0
    rows = []
    for column in names_ours + [c for c in names_theirs if c not in names_ours]:
        row = {"file": name, "column": column,
               "position_ours": names_ours.index(column) if column in names_ours else None,
               "position_theirs": names_theirs.index(column) if column in names_theirs else None,
               "dtype_ours": str(types_ours.get(column, "")), "dtype_theirs": str(types_theirs.get(column, ""))}
        row["same_dtype"] = row["dtype_ours"] == row["dtype_theirs"]
        if column not in names_ours or column not in names_theirs:
            row["verdict"] = "differs"
        elif not comparable:
            row["verdict"] = "differs"  # duplicate keys: rows cannot be matched one to one
        else:
            row.update(compare_column(take(read_column(ours_path, column), pos_ours),
                                      take(read_column(theirs_path, column), pos_theirs), tolerance))
        rows.append(row)
    table = pd.DataFrame(rows)
    keys_equal = facts["keys_only_ours"] == 0 == facts["keys_only_theirs"] and \
        facts["duplicate_keys_ours"] == 0 == facts["duplicate_keys_theirs"]
    content_equal = ours.metadata.num_rows == theirs.metadata.num_rows and set(names_ours) == set(names_theirs) \
        and keys_equal and (table.verdict != "differs").all()
    verdict = "differs" if not content_equal else \
        ("within tolerance" if (table.verdict == "within tolerance").any() else "identical")
    summary = {"file": name, "column": FILE_ROW, "verdict": verdict,
               "rows_ours": ours.metadata.num_rows, "rows_theirs": theirs.metadata.num_rows,
               "columns_ours": len(names_ours), "columns_theirs": len(names_theirs),
               "same_column_names": set(names_ours) == set(names_theirs), "same_column_order": names_ours == names_theirs,
               "columns_with_other_dtype": " ".join(table.column[~table.same_dtype]), **facts,
               "feature_version_ours": versions(ours_path), "feature_version_theirs": versions(theirs_path),
               "written_by_ours": writer(ours), "written_by_theirs": writer(theirs),
               "bytes_ours": ours_path.stat().st_size, "bytes_theirs": theirs_path.stat().st_size}
    return [summary] + rows


COLUMNS = ["file", "column", "verdict", "rows_ours", "rows_theirs", "columns_ours", "columns_theirs",
           "same_column_names", "same_column_order", "columns_with_other_dtype",
           "keys_only_ours", "keys_only_theirs", "duplicate_keys_ours", "duplicate_keys_theirs", "same_row_order",
           "feature_version_ours", "feature_version_theirs",
           "position_ours", "position_theirs", "dtype_ours", "dtype_theirs", "same_dtype",
           "nulls_ours", "nulls_theirs", "null_position_mismatches", "max_abs_diff", "rows_over_tolerance",
           "rows_different", "written_by_ours", "written_by_theirs", "bytes_ours", "bytes_theirs"]
COUNTS = ["rows_ours", "rows_theirs", "columns_ours", "columns_theirs", "keys_only_ours", "keys_only_theirs",
          "duplicate_keys_ours", "duplicate_keys_theirs", "position_ours", "position_theirs", "nulls_ours",
          "nulls_theirs", "null_position_mismatches", "rows_over_tolerance", "rows_different", "bytes_ours",
          "bytes_theirs"]


def compare(ours_dir, theirs_dir, files=FILES, tolerance=TOLERANCE):
    rows = []
    for name in files:
        if not (ours_dir / f"{name}.parquet").exists() or not (theirs_dir / f"{name}.parquet").exists():
            rows.append({"file": name, "column": FILE_ROW, "verdict": "missing in one folder"})
            continue
        rows += compare_file(name, ours_dir, theirs_dir, tolerance)
    table = pd.DataFrame(rows).reindex(columns=COLUMNS)
    table[COUNTS] = table[COUNTS].astype("Int64")  # whole numbers, blank where a field does not apply
    table["tolerance"] = tolerance
    table["ours"], table["theirs"] = str(ours_dir), str(theirs_dir)
    table["checked_on"] = pd.Timestamp.now(tz="America/New_York").strftime("%Y-%m-%d")
    return table


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ours", type=Path, default=Path("data/processed"))
    p.add_argument("--theirs", type=Path, default=Path("data/congge"))
    p.add_argument("--out", type=Path, default=Path("reports/xgboost/data_check.csv"))
    p.add_argument("--files", nargs="+", default=FILES, help="file names without .parquet")
    p.add_argument("--tolerance", type=float, default=TOLERANCE)
    args = p.parse_args(argv)
    table = compare(args.ours, args.theirs, args.files, args.tolerance)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.out, index=False)
    files = table[table.column == FILE_ROW]
    print(files[["file", "verdict", "rows_ours", "rows_theirs", "same_column_names", "same_column_order",
                 "keys_only_ours", "keys_only_theirs", "duplicate_keys_ours", "duplicate_keys_theirs",
                 "same_row_order", "feature_version_ours", "feature_version_theirs"]].T.to_string(header=False))
    columns = table[table.column != FILE_ROW]
    print(f"\ncolumns compared: {len(columns)}; identical: {int((columns.verdict == 'identical').sum())}; "
          f"within tolerance: {int((columns.verdict == 'within tolerance').sum())}; "
          f"differ: {int((columns.verdict == 'differs').sum())}; stored type differs: {int((~columns.same_dtype.astype(bool)).sum())}")
    worst = columns[columns.verdict != "identical"]
    if len(worst):
        print(worst[["file", "column", "verdict", "null_position_mismatches", "max_abs_diff", "rows_over_tolerance",
                     "rows_different"]].to_string(index=False))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
