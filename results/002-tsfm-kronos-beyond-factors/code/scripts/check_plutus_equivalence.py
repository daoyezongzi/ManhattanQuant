import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq


CLEAN = Path(__file__).resolve().parents[1] / "data" / "clean"
DATASETS = {
    "panel_daily": ["date", "code"],
    "panel_daily_csi800": ["date", "code"],
    "market_daily": ["date"],
    "market_daily_csi800": ["date"],
    "factors_weekly": ["date", "code"],
    "factors_weekly_csi1800": ["date", "code"],
}
ROUNDING_RTOL = 1e-12
ROUNDING_ATOL = 1e-12


def schema_info(schema):
    frame = schema.empty_table().to_pandas()
    return {
        "arrow_columns": [{"name": field.name, "type": str(field.type), "nullable": field.nullable}
                          for field in schema],
        "pandas_columns": [{"name": name, "dtype": str(dtype)} for name, dtype in frame.dtypes.items()],
        "pandas_index": [{"name": name, "dtype": str(frame.index.get_level_values(i).dtype)}
                         for i, name in enumerate(frame.index.names)],
    }


def read_keys(file, names):
    keys = file.read(columns=names).to_pandas(ignore_metadata=True)
    if keys.isna().any().any():
        raise ValueError(f"主键字段含有空值 {names}")
    if len(names) == 1:
        return pd.Index(keys[names[0]])
    return pd.MultiIndex.from_frame(keys)


def read_column(file, name, positions):
    column = file.read(columns=[name]).column(0).to_pandas()
    return column if positions is None else column.iloc[positions].reset_index(drop=True)


def compare_column(old, new):
    old_null = old.isna().to_numpy()
    new_null = new.isna().to_numpy()
    null_mismatch = old_null ^ new_null
    valid = ~(old_null | new_null)
    unequal = null_mismatch.copy()
    unequal[valid] = old[valid].ne(new[valid]).to_numpy()
    rounding = np.zeros(len(old), dtype=bool)
    max_diff = None
    infinite_diff = 0
    max_position = None
    if (pd.api.types.is_numeric_dtype(old.dtype) and not pd.api.types.is_bool_dtype(old.dtype)
            and pd.api.types.is_numeric_dtype(new.dtype) and not pd.api.types.is_bool_dtype(new.dtype)):
        valid_positions = np.flatnonzero(valid)
        if valid_positions.size:
            old_num = old[valid].to_numpy(dtype=np.float64)
            new_num = new[valid].to_numpy(dtype=np.float64)
            numeric_unequal = unequal[valid]
            diff = np.zeros(valid_positions.size)
            with np.errstate(over="ignore"):
                np.subtract(old_num, new_num, out=diff, where=numeric_unequal)
            np.abs(diff, out=diff)
            finite = np.isfinite(diff)
            infinite_diff = int(np.count_nonzero(~finite))
            if finite.any():
                max_diff = float(np.max(diff, where=finite, initial=0.0))
            if numeric_unequal.any():
                max_position = int(valid_positions[diff.argmax()])
            rounding[valid_positions] = (numeric_unequal & finite & np.isfinite(old_num) & np.isfinite(new_num)
                                         & (diff <= ROUNDING_ATOL + ROUNDING_RTOL
                                            * np.maximum(np.abs(old_num), np.abs(new_num))))
    unequal_count = int(unequal.sum())
    rounding_count = int(rounding.sum())
    null_count = int(null_mismatch.sum())
    summary = {
        "equal_rows": len(old) - unequal_count,
        "equality_share": 1 - unequal_count / len(old) if len(old) else None,
        "different_rows": unequal_count,
        "numeric_rounding_rows": rounding_count,
        "missing_value_difference_rows": null_count,
        "other_value_difference_rows": unequal_count - rounding_count - null_count,
        "max_abs_diff": "Infinity" if infinite_diff else max_diff,
        "infinite_abs_diff_rows": infinite_diff,
    }
    return summary, unequal, rounding, null_mismatch, max_position


def json_value(value):
    if pd.isna(value):
        return None
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return str(value)
    return value


def row_evidence(keys, dataset, status, changed_mask, rounding_mask, missing_mask):
    if isinstance(keys, pd.MultiIndex):
        date = keys.get_level_values("date")
        code = pa.array(keys.get_level_values("code"), type=pa.string())
    else:
        date = keys
        code = pa.nulls(len(keys), type=pa.string())
    return pa.table({
        "dataset": pa.repeat(dataset, len(keys)),
        "date": pa.array(date, type=pa.timestamp("ns")),
        "code": code,
        "key_status": pa.repeat(status, len(keys)),
        "changed_mask": pa.array(changed_mask, type=pa.uint64()),
        "numeric_rounding_mask": pa.array(rounding_mask, type=pa.uint64()),
        "missing_value_mask": pa.array(missing_mask, type=pa.uint64()),
    })


def compare_files(baseline, candidate, key_names):
    with pq.ParquetFile(baseline) as old_file, pq.ParquetFile(candidate) as new_file:
        old_schema = old_file.schema_arrow
        new_schema = new_file.schema_arrow
        old_info = schema_info(old_schema)
        new_info = schema_info(new_schema)
        old_keys = read_keys(old_file, key_names)
        new_keys = read_keys(new_file, key_names)
        if not old_keys.is_unique or not new_keys.is_unique:
            raise ValueError(f"存在重复主键 {baseline.name} 或 {candidate.name}")

        same_order = old_keys.equals(new_keys)
        if same_order:
            old_positions = new_positions = None
            matched_keys = old_keys
            old_only = old_keys[:0]
            new_only = new_keys[:0]
        else:
            new_by_old = new_keys.get_indexer(old_keys)
            matched = new_by_old >= 0
            old_positions = np.flatnonzero(matched)
            new_positions = new_by_old[matched]
            matched_keys = old_keys[matched]
            old_only = old_keys[~matched]
            new_only = new_keys[~new_keys.isin(matched_keys)]

        value_fields = [name for name in old_schema.names if name not in key_names and name in new_schema.names]
        if len(value_fields) > 64:
            raise ValueError(f"差异位掩码超过 64 个字段 {baseline.name}")
        masks = [np.zeros(len(matched_keys), dtype=np.uint64) for _ in range(3)]
        columns = {}
        for bit, name in enumerate(value_fields):
            old = read_column(old_file, name, old_positions)
            new = read_column(new_file, name, new_positions)
            summary, unequal, rounding, missing, max_position = compare_column(old, new)
            summary["row_mask_bit"] = bit
            if unequal.any():
                position = max_position if max_position is not None else int(unequal.argmax())
                key = matched_keys[position]
                values = key if isinstance(key, tuple) else (key,)
                summary["example"] = {
                    "key": dict(zip(key_names, map(json_value, values), strict=True)),
                    "baseline": json_value(old.iloc[position]),
                    "plutus": json_value(new.iloc[position]),
                }
            columns[name] = summary
            for mask, changes in zip(masks, (unequal, rounding, missing), strict=True):
                mask[changes] |= np.uint64(1 << bit)

    row_changed = masks[0] != 0
    dataset = baseline.stem
    evidence = [row_evidence(matched_keys[row_changed], dataset, "matched", *(mask[row_changed] for mask in masks))]
    for keys, status in ((old_only, "baseline_only"), (new_only, "plutus_only")):
        if len(keys):
            zeros = np.zeros(len(keys), dtype=np.uint64)
            evidence.append(row_evidence(keys, dataset, status, zeros, zeros, zeros))

    return {
        "baseline_file": baseline.name,
        "plutus_file": candidate.name,
        "schema_equal": old_info == new_info,
        "arrow_schema_metadata_equal": old_schema.equals(new_schema, check_metadata=True),
        "baseline_schema": old_info,
        "plutus_schema": new_info,
        "key_columns": key_names,
        "key_order_equal": same_order,
        "key_sets_equal": not (len(old_only) or len(new_only)),
        "keys_unique": True,
        "baseline_rows": len(old_keys),
        "plutus_rows": len(new_keys),
        "common_rows": len(matched_keys),
        "baseline_only_rows": len(old_only),
        "plutus_only_rows": len(new_only),
        "different_common_rows": int(row_changed.sum()),
        "numeric_rounding_only_common_rows": int((row_changed & (masks[0] == masks[1])).sum()),
        "columns": columns,
    }, pa.concat_tables(evidence)


def main():
    report_path = CLEAN / "plutus_equivalence.json"
    evidence_path = CLEAN / "plutus_equivalence_rows.parquet"
    for path in (report_path, evidence_path):
        if path.exists():
            raise FileExistsError(path)
    pairs = [(CLEAN / f"{name}.parquet", CLEAN / f"{name}_plutus.parquet", keys)
             for name, keys in DATASETS.items()]
    for baseline, candidate, _ in pairs:
        if not baseline.is_file():
            raise FileNotFoundError(baseline)
        if not candidate.is_file():
            raise FileNotFoundError(candidate)
    report = {
        "rounding_rtol": ROUNDING_RTOL,
        "rounding_atol": ROUNDING_ATOL,
        "row_evidence_file": evidence_path.name,
        "row_evidence_encoding": "Each set bit maps to a column's row_mask_bit in its dataset. "
                                 "Nonmatching keys have zero masks and a separate key_status.",
        "datasets": {},
    }
    evidence = []
    for baseline, candidate, keys in pairs:
        summary, rows = compare_files(baseline, candidate, keys)
        report["datasets"][baseline.stem] = summary
        if len(rows):
            evidence.append(rows)
        print(f"{baseline.stem}: {summary['common_rows']:,} common keys, "
              f"{summary['different_common_rows']:,} with differences", flush=True)

    with evidence_path.open("xb") as output:
        pq.write_table(pa.concat_tables(evidence or [rows]), output, compression="zstd")
    with report_path.open("x", encoding="utf-8") as output:
        json.dump(report, output, ensure_ascii=False, indent=2, allow_nan=False)
        output.write("\n")


if __name__ == "__main__":
    main()
