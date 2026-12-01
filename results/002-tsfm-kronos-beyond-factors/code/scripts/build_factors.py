import argparse
from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CLEAN = ROOT / "data" / "clean"
sys.path.insert(0, str(ROOT / "src"))

from kfactors import build_weekly_factors
from kfactors.weekly import UNIVERSES
from kreval import assert_no_lookahead


def write_factors(panel, market, universe_pit, output, *, universe="csi800"):
    weekly = build_weekly_factors(panel, market, universe_pit, universe=universe)
    assert_no_lookahead(weekly.rename(columns={"fwd_ret_5": "fwd_ret"}))
    weekly.to_parquet(output)
    return weekly


def main():
    parser = argparse.ArgumentParser(description="生成周度因子、交易限制和远期收益。")
    parser.add_argument("--panel", type=Path, help="默认按股票池读取 Plutus 日频面板。")
    parser.add_argument("--market", type=Path, help="默认按股票池读取 Plutus 市场日频文件。")
    parser.add_argument("--universe-pit", type=Path, default=CLEAN / "universe_pit.parquet")
    parser.add_argument("--universe", choices=UNIVERSES, default="csi800")
    parser.add_argument("--output", type=Path, help="默认写入对应股票池的 Plutus 周度因子文件。")
    args = parser.parse_args()

    panel_suffix = "_csi800" if args.universe in {"csi300", "csi500", "csi800"} else ""
    factor_suffix = "" if args.universe == "csi800" else f"_{args.universe}"
    panel_path = args.panel or CLEAN / f"panel_daily{panel_suffix}_plutus.parquet"
    market_path = args.market or CLEAN / f"market_daily{panel_suffix}_plutus.parquet"
    output = args.output or CLEAN / f"factors_weekly{factor_suffix}_plutus.parquet"

    panel = pd.read_parquet(panel_path)
    market = pd.read_parquet(market_path)
    pit = pd.read_parquet(args.universe_pit) if args.universe_pit.exists() else None
    weekly = write_factors(panel, market, pit, output, universe=args.universe)
    source = args.universe_pit if pit is not None else "all panel codes"
    print(f"{output}: {len(weekly):,} rows; universe source: {source}")


if __name__ == "__main__":
    main()
