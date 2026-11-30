import pandas as pd

from download import OUT, RAW


STRATEGY_STARTS = {'001050': pd.Timestamp('2023-04-25')}


def main():
    paths = sorted((RAW / 'fund_basic').glob('o2_first_stage_[OE]_*.parquet'))
    pages = [pd.read_parquet(path) for path in paths]
    for path, page in zip(paths, pages):
        print(path.name, len(page))
    if len(pages) != 7 or len(pages[-1]) >= 15000:
        raise ValueError('基金清单分页未完成')
    basic = pd.concat(pages, ignore_index=True)
    if basic.ts_code.duplicated().any():
        raise ValueError('基金清单分页出现重复代码')
    names = basic.name.str.normalize('NFKC')
    benchmarks = basic.benchmark.str.normalize('NFKC')
    enhanced = names.str.contains('增强|指增', na=False)
    picks = []
    for index in ['1000', '500']:
        pattern = rf'(?:中证(?:小盘)?|CSI)\s*{index}(?![0-9])'
        named = names.str.contains(pattern, case=False, na=False)
        benchmarked = benchmarks.str.contains(pattern, case=False, na=False)
        direct = ~names.str.contains('联接|连接|精明|500SNLV|500低波|500质量|500成长|500等权|500价值|500行业|500ESG', na=False)
        equity = ~basic.fund_type.str.contains('债券|货币', na=False)
        index_strategy = named | names.str.contains('指数', na=False)
        selection = basic[enhanced & direct & equity & index_strategy & (named | benchmarked)].copy()
        selection['index'] = f'csi{index}'
        selection['match_basis'] = 'name'
        selection.loc[benchmarked, 'match_basis'] = 'benchmark'
        picks.append(selection)
    funds = pd.concat(picks, ignore_index=True)
    funds['found_date'] = pd.to_datetime(funds.found_date, format='%Y%m%d')
    funds['end_date'] = funds[['due_date', 'delist_date']].apply(pd.to_datetime, format='%Y%m%d').min(axis=1)
    funds = funds[funds.found_date.notna() & (funds.end_date.isna() | funds.end_date.ge('2019-01-01'))].copy()
    funds['product'] = (funds.name.str.normalize('NFKC').str.replace(r'[-－（(]?[A-Z](?:类)?[)）]?$','', regex=True)
                        .str.replace(r'\s+', '', regex=True))
    funds['code'] = funds.ts_code.str.split('.').str[0]
    funds = funds.sort_values(['found_date', 'ts_code', 'index'])
    funds['product_id'] = funds.groupby(['index', 'management', 'product'])['code'].transform('first')
    funds['strategy_date'] = funds.product_id.map(STRATEGY_STARTS).fillna(funds.found_date)
    funds.drop(columns=['code']).to_csv(OUT / 'fund_classes.csv', index=False, encoding='utf-8-sig')
    products = funds.drop_duplicates(['index', 'product_id']).copy()
    products.drop(columns=['code']).to_csv(OUT / 'funds.csv', index=False, encoding='utf-8-sig')
    print('share classes', funds.groupby('index').size().to_dict())
    print('products', products.groupby('index').size().to_dict())
    print(products[['index', 'ts_code', 'name', 'found_date', 'strategy_date', 'match_basis', 'benchmark']].to_string(index=False))


if __name__ == '__main__':
    main()
