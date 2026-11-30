import sqlite3

import numpy as np
import pandas as pd
from scipy.stats import t

from market import INDEXES, OUT, membership, trading_day
from public_holdings import STORE


def load_holdings():
    with sqlite3.connect(f'{STORE.as_uri()}?mode=ro', uri=True) as conn:
        requests = pd.read_sql('SELECT code, date, status, rows FROM requests', conn, parse_dates=['date'])
        holdings = pd.read_sql('SELECT code, date, symbol, exchange, value, shares FROM holdings', conn,
                               parse_dates=['date'])
    exchanges = holdings.exchange.map({'CNSESH': 'SH', 'CNSESZ': 'SZ', 'CNSEBJ': 'BJ'})
    holdings['ticker'] = holdings.symbol + '.' + exchanges
    holdings = holdings[holdings.value.gt(0)].copy()
    holdings = holdings.groupby(['code', 'date', 'symbol', 'exchange', 'ticker'], dropna=False, as_index=False)[['value', 'shares']].sum()
    print('public requests', requests.groupby('status').size().to_dict())
    print('exchange rows', holdings.groupby('exchange', dropna=False).size().to_dict())
    return requests, holdings


def fund_distribution(holdings, funds, members):
    usable = holdings[holdings.date.dt.month.isin([6, 12]) & holdings.date.le(members.index[-1])]
    usable = usable.merge(funds[['product_id', 'strategy_date', 'end_date']], left_on='code',
                          right_on='product_id', validate='many_to_one')
    usable = usable[usable.date.ge(usable.strategy_date) & (usable.end_date.isna() | usable.date.lt(usable.end_date))]
    rows = []
    for date, block in usable.groupby('date'):
        snapshot = members.loc[trading_day(members.index, date)]
        is_member = block.ticker.isin(snapshot[snapshot].index)
        totals = block.groupby('code').value.sum()
        member_totals = block[is_member].groupby('code').value.sum()
        ratio = member_totals.reindex(totals.index, fill_value=0) / totals
        rows.append(pd.DataFrame({'date': date, 'code': totals.index, 'stock_value': totals.values,
                                  'component_ratio': ratio.values}))
    return pd.concat(rows, ignore_index=True)


def nearest_pairs(frame, caliper):
    entries = frame[frame.post_member].sort_values(['rank', 'ticker']).reset_index(drop=True)
    controls = frame[~frame.post_member].sort_values(['rank', 'ticker']).reset_index(drop=True)
    if entries.empty or controls.empty:
        return pd.DataFrame()
    distance = np.abs(entries['rank'].to_numpy()[:, None] - controls['rank'].to_numpy()[None, :])
    neighbor = distance.argmin(axis=1)
    gap = distance[np.arange(len(entries)), neighbor]
    pairs = entries.add_prefix('added_').join(controls.iloc[neighbor].reset_index(drop=True).add_prefix('control_'))
    return pairs.assign(rank_gap=gap).loc[gap <= caliper].copy()


def estimate_review(frame, holdings, funds, caliper):
    before, after = frame[['before', 'after']].iloc[0]
    active = funds[funds.strategy_date.le(before) & (funds.end_date.isna() | funds.end_date.gt(after))]
    prior = holdings[holdings.date.eq(before) & holdings.code.isin(active.product_id)]
    current = holdings[holdings.date.eq(after) & holdings.code.isin(active.product_id)]
    common = set(prior.code) & set(current.code)
    if not common:
        return pd.DataFrame(), len(active), 0
    frame = frame.copy()
    for label, block in [('pre', prior), ('post', current)]:
        stocks = block[block.code.isin(common) & block.ticker.notna()].groupby('ticker')
        totals = stocks.value.sum()
        counts = stocks.code.nunique()
        frame[f'{label}_count'] = frame.ticker.map(counts).fillna(0)
        frame[f'{label}_ratio'] = frame.ticker.map(totals).fillna(0) / frame[f'{label}_mv']
    frame['count_change'] = frame.post_count - frame.pre_count
    frame['pp_change'] = 100 * (frame.post_ratio - frame.pre_ratio)
    pairs = nearest_pairs(frame, caliper)
    if not pairs.empty:
        pairs['count_diff'] = pairs.added_count_change - pairs.control_count_change
        pairs['pp_diff'] = pairs.added_pp_change - pairs.control_pp_change
        pairs['day_equivalent'] = pairs.pp_diff / 100 * pairs.added_post_mv / pairs.added_adv
    return pairs, len(active), len(common)


def main():
    funds = pd.read_csv(OUT / 'funds.csv', dtype={'product_id': str}, parse_dates=['strategy_date', 'end_date'])
    requests, holdings = load_holdings()
    market = pd.read_parquet(OUT / 'market.parquet')
    reviews = pd.read_csv(OUT / 'reviews.csv')
    distributions, pairs_by_index, coverage = [], [], []
    for index in INDEXES:
        index_funds = funds[funds['index'].eq(index)]
        members = membership(index)
        dist = fund_distribution(holdings, index_funds, members).assign(index=index)
        distributions.append(dist)
        for review, frame in market[market['index'].eq(index)].groupby('review'):
            for caliper in [10, 25, 50]:
                pairs, expected, available = estimate_review(frame, holdings, index_funds, caliper)
                coverage.append(dict(index=index, review=review, caliper=caliper, expected_funds=expected,
                                     balanced_funds=available, matched=len(pairs)))
                if not pairs.empty:
                    pairs_by_index.append(pairs.assign(index=index, review=review, caliper=caliper))
    distributions = pd.concat(distributions, ignore_index=True)
    distributions.to_parquet(OUT / 'fund_component_ratios.parquet', index=False)
    print('fund-period component ratio percentiles')
    for index, block in distributions.groupby('index'):
        ratios = block.component_ratio
        print(index, 'funds', block.code.nunique(), 'reports', len(block),
              'any complete', block.date.min().date(), block.date.max().date(),
              'mean', ratios.mean(), 'quantiles', ratios.quantile([0, .10, .25, .50, .75, .90, 1]).to_dict(),
              'at least 80%', ratios.ge(.8).mean(), 'above 80%', ratios.gt(.8).mean())
        latest = block[block.date.eq(block.date.max())]
        print(index, 'latest funds', len(latest), 'stock value CNY', latest.stock_value.sum())
    coverage = pd.DataFrame(coverage).merge(reviews, on=['index', 'review'], validate='many_to_one')
    coverage.to_csv(OUT / 'coverage.csv', index=False)
    print(coverage[coverage.caliper.eq(25)].to_string(index=False))
    pairs = pd.concat(pairs_by_index, ignore_index=True)
    pairs.to_parquet(OUT / 'matched_pairs.parquet', index=False)
    metrics = ['added_count_change', 'control_count_change', 'count_diff', 'added_pp_change',
               'control_pp_change', 'pp_diff', 'day_equivalent']
    review_means = pairs.groupby(['index', 'caliper', 'review'])[metrics].mean()
    review_means.to_csv(OUT / 'review_estimates.csv')
    summaries = []
    for (index, caliper), block in review_means.groupby(level=['index', 'caliper']):
        n = len(block)
        means = block[metrics].mean()
        errors = t.ppf(.975, n - 1) * block[metrics].sem()
        pair_block = pairs[pairs['index'].eq(index) & pairs.caliper.eq(caliper)]
        print(index, caliper, 'reviews', n, 'pairs', len(pair_block), 'unique stock/review controls',
              pair_block[['review', 'control_ticker']].drop_duplicates().shape[0],
              'rank gaps median/max', pair_block.rank_gap.median(), pair_block.rank_gap.max(),
              'positive review differences', block[['count_diff', 'pp_diff', 'day_equivalent']].gt(0).sum().to_dict())
        for metric in metrics:
            summaries.append(dict(index=index, caliper=caliper, metric=metric, reviews=n, pairs=len(pair_block),
                                  mean=means[metric], ci_lower=means[metric] - errors[metric],
                                  ci_upper=means[metric] + errors[metric]))
    summary = pd.DataFrame(summaries)
    summary.to_csv(OUT / 'summary.csv', index=False)
    print(summary.to_string(index=False))
    print('reports with matching holdings', requests.query("status == 'success'").shape[0])


if __name__ == '__main__':
    main()
