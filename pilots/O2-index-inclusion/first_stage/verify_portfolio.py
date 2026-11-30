import re
import sqlite3

import fitz
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util import Retry

from public_holdings import STORE, fetch


PDF = 'https://static.cninfo.com.cn/finalpage/2026-08-31/1225532290.PDF'
DATE = '2026-06-30'
MAIN_FUND = '161039'
OTHER_CLASS = '013331'


def main():
    with requests.Session() as session:
        session.mount('https://', HTTPAdapter(max_retries=Retry(total=3, backoff_factor=.7)))
        response = session.get(PDF, timeout=15)
        response.raise_for_status()
    assert response.content.startswith(b'%PDF-')
    rows = []
    with fitz.open(stream=response.content, filetype='pdf') as report:
        for page_number in range(44, 69):
            for table in report[page_number].find_tables().tables:
                if table.col_count != 6:
                    continue
                for row in table.extract():
                    if re.fullmatch('[0-9]{6}', row[1] or '') and re.fullmatch('[0-9]+', row[0] or ''):
                        rows.append((row[1], float(row[3].replace(',', '')), float(row[4].replace(',', ''))))
    pdf = pd.DataFrame(rows, columns=['symbol', 'shares', 'value']).groupby('symbol').sum()
    with sqlite3.connect(f'{STORE.as_uri()}?mode=ro', uri=True) as conn:
        source = pd.read_sql('SELECT symbol, shares, value FROM holdings WHERE code = ? AND date = ?',
                             conn, params=[MAIN_FUND, DATE]).groupby('symbol').sum()
    assert not source.empty and source.index.equals(pdf.index)
    assert source.shares.equals(pdf.shares)
    delta = source.value - pdf.value
    print('official vs Sina', MAIN_FUND, DATE, 'stocks', len(source), 'shares', source.shares.sum(),
          'values', round(pdf.value.sum(), 2), round(source.value.sum(), 2),
          'total difference', round(delta.sum(), 2), 'max absolute difference', round(delta.abs().max(), 2))
    status, alternate, detail = fetch((OTHER_CLASS, DATE))
    if status != 'success':
        raise ValueError(f'{OTHER_CLASS}: {status} {detail}')
    other = pd.DataFrame(alternate, columns=['code', 'date', 'symbol', 'exchange', 'value', 'shares'])
    assert source.equals(other.groupby('symbol')[['shares', 'value']].sum())
    print('share-class equality', MAIN_FUND, OTHER_CLASS, DATE, len(source))


if __name__ == '__main__':
    main()
