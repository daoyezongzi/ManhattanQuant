import argparse
import os
import time
from pathlib import Path

import pandas as pd
import tushare as ts


ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'out'
RAW = Path(os.environ['PLUTUS_ROOT']) / 'rawData' / 'tushare'
FIELDS = 'ts_code,name,management,fund_type,found_date,due_date,delist_date,benchmark,status,market'
PORTFOLIO_FIELDS = 'ts_code,ann_date,end_date,symbol,mkv,amount,stk_mkv_ratio'


class Downloader:
    def __init__(self):
        self.client = ts.pro_api()
        self.last_request = 0.0

    def query(self, api, key, **params):
        path = RAW / api / f'o2_first_stage_{key}.parquet'
        if path.exists():
            return pd.read_parquet(path)
        for attempt in range(4):
            time.sleep(max(0, 0.35 - (time.monotonic() - self.last_request)))
            try:
                frame = self.client.query(api, **params)
            except Exception as error:
                message = str(error)
                if '权限' in message or '积分不足' in message:
                    time.sleep(0.7)
                    raise PermissionError(api) from None
                time.sleep(0.7 * 2**attempt)
                if attempt == 3:
                    reason = type(error).__name__
                    if '每分钟' in message or '每小时' in message:
                        reason = '请求频率受限'
                    raise RuntimeError(f'{api} {key}: {reason}') from None
            else:
                path.parent.mkdir(exist_ok=True)
                frame.to_parquet(path, index=False)
                return frame
            finally:
                self.last_request = time.monotonic()

    def probe(self):
        calls = {
            'fund_basic': ('probe', dict(ts_code='007994.OF', market='O', fields=FIELDS)),
            'fund_portfolio': ('probe_period', dict(ts_code='007994.OF', period='20250630', fields=PORTFOLIO_FIELDS)),
            'fund_share': ('probe', dict(ts_code='007994.OF', start_date='20250630', end_date='20250704')),
            'fund_nav': ('probe_assets', dict(ts_code='007994.OF', market='O', start_date='20250630',
                                             end_date='20250704', fields='ts_code,ann_date,nav_date,net_asset,total_netasset')),
        }
        evidence = []
        for api, (key, params) in calls.items():
            try:
                frame = self.query(api, key, **params)
            except (PermissionError, RuntimeError) as error:
                status = '权限拒绝' if isinstance(error, PermissionError) else str(error)
                rows = None
            else:
                status, rows = '成功', len(frame)
            print(api, status, rows, flush=True)
            evidence.append(dict(api=api, status=status, rows=rows))
        pd.DataFrame(evidence).to_csv(OUT / 'permissions.csv', index=False, encoding='utf-8-sig')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=['probe', 'basic'])
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    downloader = Downloader()
    if args.mode == 'probe':
        downloader.probe()
    else:
        for market in ['O', 'E']:
            for status in ['L', 'D', 'I']:
                frame = downloader.query('fund_basic', f'{market}_{status}', market=market,
                                         status=status, fields=FIELDS)
                print('fund_basic', market, status, len(frame), flush=True)
                if len(frame) >= 15000:
                    page = downloader.query('fund_basic', f'{market}_{status}_15000', market=market,
                                            status=status, fields=FIELDS, limit=15000, offset=15000)
                    overlap = page.ts_code.isin(frame.ts_code).sum()
                    print('fund_basic offset', market, status, len(page), 'overlap', overlap, flush=True)
                    if overlap or len(page) >= 15000:
                        raise ValueError(f'fund_basic {market} {status}: 分页未完成')


if __name__ == '__main__':
    main()
