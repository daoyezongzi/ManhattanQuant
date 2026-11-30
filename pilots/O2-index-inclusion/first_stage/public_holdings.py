import argparse
import sqlite3
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util import Retry

from market import OUT


BASE = 'https://stock.finance.sina.com.cn/fundInfo'
STORE = OUT / 'public_holdings.sqlite'
WORKER = threading.local()


def fetch(job):
    code, date = job
    if not hasattr(WORKER, 'session'):
        WORKER.session = requests.Session()
        policy = Retry(total=2, backoff_factor=.7, status_forcelist=[429, 500, 502, 503, 504])
        WORKER.session.mount('https://', HTTPAdapter(max_retries=policy))
    try:
        full = date[5:7] in {'06', '12'}
        method = 'getStockHoldings' if full else 'getStockTenHoldings'
        page = 'CGMX' if full else 'ZCGP'
        url = f'{BASE}/api/openapi.php/CaihuiFundInfoService.{method}'
        response = WORKER.session.get(url, params={'symbol': code, 'date': date}, timeout=(6, 15),
                                      headers={'Referer': f'{BASE}/view/FundInfo_{page}.php?symbol={code}'})
        response.raise_for_status()
        result = response.json()['result']
        data = result['data']
        if not data or not data.get('rs'):
            return 'empty', [], ''
        if pd.Timestamp(data['date']).date().isoformat() != date:
            return 'date_mismatch', [], str(data['date'])
        rows = [(code, date, str(row['symbol']), row.get('EXCHANGE'), float(row['ccsz']),
                 float(row['ccgs'])) for row in data['rs']]
        if not full and len(rows) > 10:
            return 'unexpected_rows', [], str(len(rows))
        return 'success', rows, ''
    except (requests.RequestException, ValueError, KeyError, TypeError) as error:
        return 'error', [], f'{type(error).__name__}: {error}'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--retry-errors', action='store_true')
    parser.add_argument('--half-only', action='store_true')
    parser.add_argument('--sample', action='store_true')
    args = parser.parse_args()
    funds = pd.read_csv(OUT / 'funds.csv', dtype={'product_id': str}, parse_dates=['strategy_date', 'end_date'])
    quarters = pd.date_range('2019-01-01', pd.Timestamp.today().normalize(), freq='QE')
    if args.half_only:
        quarters = quarters[quarters.month.isin([6, 12])]
    jobs = [(fund.product_id, date.strftime('%Y-%m-%d')) for fund in funds.itertuples(index=False)
            for date in quarters if date >= fund.strategy_date and (pd.isna(fund.end_date) or date < fund.end_date)]
    jobs = list(dict.fromkeys(jobs))
    if args.sample:
        jobs = [job for job in jobs if job[0] in {'161039', '007994'} and job[1].startswith('2025')]
    with sqlite3.connect(STORE) as conn:
        conn.executescript('''
            CREATE TABLE IF NOT EXISTS requests (
                code TEXT, date TEXT, status TEXT, rows INTEGER, detail TEXT, PRIMARY KEY (code, date)
            );
            CREATE TABLE IF NOT EXISTS holdings (
                code TEXT, date TEXT, symbol TEXT, exchange TEXT, value REAL, shares REAL
            );
            CREATE INDEX IF NOT EXISTS holdings_lookup ON holdings (code, date);
        ''')
        completed = conn.execute('SELECT code, date, status FROM requests').fetchall()
        skip = {(code, date) for code, date, status in completed
                if status == 'success' or not args.retry_errors}
        pending = [job for job in jobs if job not in skip]
        print(f'expected={len(jobs)} pending={len(pending)}', flush=True)
        with ThreadPoolExecutor(max_workers=8) as pool:
            futures = {pool.submit(fetch, job): job for job in pending}
            for count, future in enumerate(as_completed(futures), 1):
                code, date = futures[future]
                status, rows, detail = future.result()
                with conn:
                    conn.execute('REPLACE INTO requests VALUES (?, ?, ?, ?, ?)', (code, date, status, len(rows), detail))
                    if rows:
                        conn.executemany('INSERT INTO holdings VALUES (?, ?, ?, ?, ?, ?)', rows)
                if args.sample or count % 25 == 0 or count == len(pending):
                    totals = conn.execute('SELECT status, count(*) FROM requests GROUP BY status').fetchall()
                    print(count, code, date, status, len(rows), totals, flush=True)


if __name__ == '__main__':
    main()
