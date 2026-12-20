"Проверка файлов ответа на соответствие правилам задачи"
import polars as pl, sys, os
from common import *

cat = catalog(); msg = pl.scan_parquet(HIST).filter(pl.col('e') == 2).select('u', 'i').unique().collect()
for rf, af in (('requests.parquet', 'answer.csv'), ('requests_extra.parquet', 'answer_extra.csv')):
    if not os.path.exists(af): continue
    raw, a = pl.read_parquet(rf), pl.read_csv(af, schema_overrides={'item_ids': pl.String})
    x = (a.with_columns(pl.col('item_ids').fill_null('').str.split(' ')).explode('item_ids')
         .filter(pl.col('item_ids') != '').with_columns(pl.col('item_ids').cast(pl.Int32).alias('i')).join(raw, on='request_id'))
    y = x.join(cat, on='i', how='left').join(cat.rename({'i': 'anchor_item_id', 'cmc': 'mc', 'creg': 'reg', 'cloc': 'al'}), on='anchor_item_id')
    n = x.group_by('request_id').len()['len']
    print(af, f'{os.path.getsize(af)/1e6:.2f} MB', a.columns, {
        'ids match': a['request_id'].sort().equals(raw['request_id'].sort()), 'rows': a.height, 'min/max items': (n.min(), n.max()),
        'rows with <10': int((n < 10).sum()) + a.height - len(n), 'duplicates': x.height - x.select('request_id', 'i').unique().height,
        'inactive': y['cmc'].null_count(), 'other mc/reg': y.filter((pl.col('cmc') != pl.col('mc')) | (pl.col('creg') != pl.col('reg'))).height,
        'anchor in list': x.filter(pl.col('i') == pl.col('anchor_item_id')).height,
        'already messaged': x.join(msg, left_on=['user_id', 'i'], right_on=['u', 'i'], how='semi').height})
