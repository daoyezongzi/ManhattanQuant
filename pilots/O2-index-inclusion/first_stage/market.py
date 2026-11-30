import os
from pathlib import Path

import numpy as np
import pandas as pd


PILOT = Path(__file__).resolve().parents[1]
OUT = PILOT / 'first_stage' / 'out'
FIN = Path(os.environ['PLUTUS_ROOT']) / 'finData'
INDEXES = ['csi1000', 'csi500']


def membership(index):
    folder = FIN / index / 'tensor'
    dates = pd.to_datetime(np.load(folder / 'dates.npy', allow_pickle=True))
    tickers = [value.split(':')[1] for value in np.load(folder / 'security_ids.npy', allow_pickle=True)]
    return pd.DataFrame(np.load(folder / 'membership_mask.npy'), index=dates, columns=tickers, dtype=bool)


def trading_day(days, date):
    return days[days.searchsorted(date, side='right') - 1]


def reconstruct_rank(daily, securities, excluded, index, cut):
    start = cut - pd.DateOffset(years=1) + pd.Timedelta(days=1)
    window = daily.loc[start:cut]
    latest = window.loc[window.index.max()].set_index('ticker')
    means = window.groupby('ticker')[['total_mv', 'amount']].mean().join(securities[['list_date']])
    means = means.join(latest[['is_st']], how='inner')
    eligible = means[means.list_date.le(cut - pd.DateOffset(months=3)) & means.is_st.eq(False)]
    excluded = excluded[excluded].index
    if index == 'csi500':
        excluded = excluded.union(eligible.nlargest(300, 'total_mv').index)
    eligible = eligible[~eligible.index.isin(excluded)]
    eligible = eligible[eligible.amount.ge(eligible.amount.quantile(.2))]
    return eligible.total_mv.rank(ascending=False, method='first')


def main():
    OUT.mkdir(exist_ok=True)
    members = {index: membership(index) for index in [*INDEXES, 'csi300']}
    days = members['csi1000'].index
    cols = ['trade_date', 'ticker', 'total_mv', 'circ_mv', 'amount', 'is_st']
    daily = pd.concat([pd.read_parquet(path, columns=cols)
                       for path in sorted((FIN / 'cn_ashare' / 'daily').glob('*.parquet'))], ignore_index=True)
    daily['trade_date'] = pd.to_datetime(daily.trade_date)
    daily = daily.set_index('trade_date').sort_index()
    securities = pd.read_parquet(FIN / 'cn_ashare' / 'reference' / 'securities.parquet',
                                 columns=['ticker', 'list_date']).set_index('ticker')
    panel_path = PILOT / 'out' / 'pilot_panel.parquet'
    panel = pd.read_parquet(panel_path, columns=['review', 'ticker', 'rank']).set_index(['review', 'ticker'])['rank']
    ranks = panel.groupby(level='review')
    rank_reviews = set(panel.index.get_level_values('review'))
    market = []
    reviews = []
    for after in pd.date_range('2020-06-30', days[-1], freq='2QE-DEC'):
        before = after - pd.offsets.QuarterEnd(2)
        if before < days[0]:
            continue
        pre_month = after - pd.offsets.MonthEnd(1)
        cut = after - pd.offsets.MonthEnd(2)
        review = after.strftime('%Y-%m')
        after_day = trading_day(days, after)
        pre_month_day = trading_day(days, pre_month)
        before_day = trading_day(days, before)
        before_mv = daily.loc[before_day].set_index('ticker').circ_mv
        after_mv = daily.loc[after_day].set_index('ticker').circ_mv
        adv_days = days[days <= cut][-20:]
        adv = daily.loc[adv_days[0]:adv_days[-1]].groupby('ticker').amount.mean()
        for index in INDEXES:
            pre_member = members[index].loc[pre_month_day]
            post_member = members[index].loc[after_day]
            entrants = post_member & ~pre_member
            if index == 'csi1000' and review in rank_reviews:
                rank = ranks.get_group(review).droplevel('review')
                source = 'pilot_panel'
            else:
                excluded = members['csi300'].loc[after_day]
                if index == 'csi1000':
                    excluded = excluded | members['csi500'].loc[after_day]
                rank = reconstruct_rank(daily, securities, excluded, index, cut)
                source = 'reconstructed'
            frame = rank.rename('rank').to_frame().join(before_mv.rename('pre_mv')).join(after_mv.rename('post_mv'))
            frame = frame.join(adv.rename('adv')).join(pre_member.rename('pre_member')).join(post_member.rename('post_member'))
            frame[['pre_member', 'post_member']] = frame[['pre_member', 'post_member']].eq(True)
            frame = frame[frame[['pre_mv', 'post_mv', 'adv']].gt(0).all(axis=1)]
            frame = frame[~frame.pre_member].copy()
            frame['index'] = index
            frame['review'] = review
            frame['before'] = before
            frame['after'] = after
            market.append(frame.rename_axis('ticker').reset_index())
            reviews.append(dict(index=index, review=review, rank_source=source, entrants=int(entrants.sum()),
                                ranked_entrants=int(frame.post_member.sum())))
    pd.concat(market).to_parquet(OUT / 'market.parquet', index=False)
    audit = pd.DataFrame(reviews)
    audit.to_csv(OUT / 'reviews.csv', index=False)
    print(audit.to_string(index=False))


if __name__ == '__main__':
    main()
