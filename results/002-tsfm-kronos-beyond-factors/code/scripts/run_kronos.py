import argparse
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CLEAN = ROOT / "data" / "clean"
sys.path.insert(0, str(ROOT / "src"))
cuda_site = ROOT / "third_party" / "cuda_torch"
if cuda_site.is_dir():
    sys.path.insert(0, str(cuda_site))

import kinfer.sampling as sampling
from kinfer.sampling import load_predictor, predict_paths
from kinfer.windows import PANEL_COLUMNS, Panel, load_calendar


def load_universe(path, which, dates):
    if path.suffix == ".txt":
        return dict.fromkeys(dates, sorted(set(path.read_text(encoding="utf-8").split())))
    members = pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path, dtype={"code": str})
    if "date" not in members:
        return dict.fromkeys(dates, sorted(members["code"].unique()))

    members["date"] = pd.to_datetime(members["date"])
    available = pd.DatetimeIndex(members["date"].unique()).sort_values()
    if any(date < available[0] or date > available[-1] for date in dates):
        raise ValueError(f"Rebalance date outside universe coverage {available[0].date()}..{available[-1].date()}")
    snapshots = available[available.searchsorted(dates, side="right") - 1]
    members = members.loc[members["date"].isin(snapshots)]
    if "in_csi300" in members:
        index_count = {"csi300": 1, "csi800": 2, "csi1800": 3}[which]
        flags = ["in_csi300", "in_csi500", "in_csi1000"][:index_count]
        members = members.loc[members[flags].any(axis=1)]
    by_date = members.groupby("date")["code"].agg(lambda codes: sorted(set(codes)))
    return {date: by_date.get(snapshot, []) for date, snapshot in zip(dates, snapshots)}


def result_frames(date, codes, windows, paths):
    close_cols = [f"pred_close_h{h}" for h in range(1, 6)]
    n_samples = paths.shape[1]
    samples = pd.DataFrame(paths.reshape(-1, 5), columns=close_cols)
    samples.insert(0, "sample_id", np.tile(np.arange(n_samples, dtype=np.int16), len(codes)))
    samples.insert(0, "code", pd.Series(np.repeat(codes, n_samples), dtype="string"))
    samples.insert(0, "date", date)

    summary = pd.DataFrame(paths.mean(axis=1, dtype=np.float64), columns=[f"pred_close_mean_h{h}" for h in range(1, 6)])
    summary.insert(0, "code", pd.Series(codes, dtype="string"))
    summary.insert(0, "date", date)
    last_closes = np.array([window["close"].iloc[-1] for window in windows])
    returns = paths[:, :, -1].astype(np.float64) / last_closes[:, None] - 1
    summary["kronos_ret5"] = returns.mean(axis=1)
    summary["kronos_ret5_median"] = np.median(returns, axis=1)
    summary["kronos_ret5_std"] = returns.std(axis=1, ddof=0)
    return summary, samples


def run_dates(panel, universe, batch_size, output_dir, predictor):
    output_dir.mkdir(parents=True, exist_ok=True)
    for date, candidates in universe.items():
        stem = date.strftime("%Y-%m-%d")
        summary_file = output_dir / f"{stem}.parquet"
        sample_file = output_dir / f"{stem}.samples.parquet"
        if summary_file.exists() and sample_file.exists():
            print(f"{stem} already complete", flush=True)
            continue

        started = perf_counter()
        codes, windows = [], []
        for code in candidates:
            window = panel.window(code, date)
            if window is not None:
                codes.append(code)
                windows.append(window)
        future = panel.future_dates(date)
        batches = [
            predict_paths(predictor, windows[i:i + batch_size], future, codes[i:i + batch_size], date)
            for i in range(0, len(codes), batch_size)
        ]
        paths = np.concatenate(batches) if batches else np.empty((0, sampling.SAMPLE_COUNT, 5), dtype=np.float32)
        summary, samples = result_frames(date, codes, windows, paths)
        # 汇总文件最后发布。两份文件均存在才视为完成。
        summary_file.unlink(missing_ok=True)
        for frame, path in ((samples, sample_file), (summary, summary_file)):
            temporary = path.with_suffix(".pending")
            frame.to_parquet(temporary, index=False)
            temporary.replace(path)

        elapsed = perf_counter() - started
        print(f"{stem} {len(codes)}/{len(candidates)} series, {elapsed:.2f} s, {len(codes) / elapsed:.2f} series/s", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Run weekly Kronos forecasts on CUDA.")
    parser.add_argument("--model", choices=["small", "base"], default="small")
    parser.add_argument("--start", required=True, type=pd.Timestamp)
    parser.add_argument("--end", required=True, type=pd.Timestamp)
    parser.add_argument("--universe-file", type=Path)
    parser.add_argument("--universe", choices=["csi300", "csi800", "csi1800"], default="csi800")
    parser.add_argument("--codes-limit", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--panel-file", type=Path, help="Daily panel parquet. Defaults to the Plutus panel for the selected universe.")
    parser.add_argument("--calendar-file", type=Path, default=CLEAN / "market_daily_csi800_plutus.parquet",
                        help="Market daily parquet with a date column. Defaults to %(default)s.")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs" / "kronos")
    parser.add_argument("--sample-count", type=int, default=20,
                        help="Independent sample paths per series (spec: 20; 10 if the full run exceeds ~10 GPU-hours)")
    args = parser.parse_args()
    if args.sample_count < 1:
        parser.error("--sample-count must be positive")
    sampling.SAMPLE_COUNT = args.sample_count
    if args.start > args.end:
        parser.error("--start must be on or before --end")
    if args.codes_limit is not None and args.codes_limit < 1:
        parser.error("--codes-limit must be positive")
    if args.batch_size is not None and args.batch_size < 1:
        parser.error("--batch-size must be positive")

    output_dir = args.output_dir / args.model
    panel_suffix = "" if args.universe == "csi1800" else "_csi800"
    panel_file = args.panel_file or CLEAN / f"panel_daily{panel_suffix}_plutus.parquet"
    calendar = load_calendar(args.calendar_file)
    panel = Panel(pd.read_parquet(panel_file, columns=PANEL_COLUMNS), calendar)
    dates = panel.weekly_dates(args.start, args.end)
    dates = [date for date in dates if not all((output_dir / f"{date.date()}{suffix}").exists() for suffix in (".parquet", ".samples.parquet"))]
    if not dates:
        print("No pending rebalance dates.")
        return
    universe = load_universe(args.universe_file, args.universe, dates) if args.universe_file else dict.fromkeys(dates, sorted(panel.codes))
    if args.codes_limit is not None:
        universe = {date: codes[:args.codes_limit] for date, codes in universe.items()}
    predictor = load_predictor(ROOT, args.model)
    run_dates(panel, universe, args.batch_size or 16, output_dir, predictor)


if __name__ == "__main__":
    main()
