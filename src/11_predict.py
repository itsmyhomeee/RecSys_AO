"Топ-10 для каждого запроса: python 11_predict.py requests.parquet answer.csv"
import polars as pl, numpy as np, lightgbm as lgb, sys, time, os
from common import *
from cands import build, item_stats
from emb import add_features

src, dst, nch = sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 2
C, K = 0, 10
t0 = time.time()
cat = catalog(); h = pl.scan_parquet(HIST)
raw = pl.read_parquet(src)
req = with_q(raw.select(pl.col('user_id').alias('u'), pl.col('anchor_item_id').alias('a'),
                        (pl.col('anchor_view_offset_us') // 1_000_000).cast(pl.Int32).alias('ta')), cat)
assert req.height == raw.height, 'request lost or duplicated'
ist = item_stats(h, C, cat)
m = lgb.Booster(model_file='work/lgb_final.txt'); feats = m.feature_name()
print(f'ready {time.time()-t0:.0f}s, {req.height} requests', flush=True)
tmp = 'work/pred_' + os.path.splitext(os.path.basename(dst))[0]; os.makedirs(tmp, exist_ok=True)
for c in range(nch):
    fn = f'{tmp}/{c:03d}.parquet'
    if os.path.exists(fn): continue  # после сбоя продолжаем с готовых частей
    t1 = time.time()
    rq = req.filter(pl.col('u').hash(3) % nch == c)
    f = build(C, rq, cat, ist, log=lambda s: None)
    f = add_features(f, C, 'work/emb_0', cat)
    s = np.concatenate([m.predict(p.select(pl.col(feats).cast(pl.Float32)).to_numpy(), num_threads=14) for p in f.iter_slices(1_000_000)])
    (f.select('q', 'i', score=pl.Series(s)).sort('q', 'score', descending=[False, True])
      .group_by('q', maintain_order=True).head(K)
      .with_columns(pos=pl.int_range(pl.len()).over('q')).write_parquet(fn))
    print(f'chunk {c+1}/{nch}: {rq.height} requests, {f.height} cands, {time.time()-t1:.0f}s', flush=True)
    del f, s
res = pl.read_parquet(f'{tmp}/*.parquet').select('q', 'i', 'pos')
# если кандидатов меньше 10, добираем активные объявления региона по популярности
short = req.join(res.group_by('q').len('n'), on='q', how='left').with_columns(pl.col('n').fill_null(0)).filter(pl.col('n') < K)
print('requests to top up:', short.height, flush=True)
if short.height:
    msg = h.filter((pl.col('e') == 2) & (pl.col('t') < C)).join(short.lazy().select('u').unique(), on='u', how='semi').select('u', 'i').unique().collect()
    pool = (cat.join(short.select('mc', 'reg').unique(), left_on=['cmc', 'creg'], right_on=['mc', 'reg'], how='semi')
            .join(ist.select('i', 'it_pop'), on='i', how='left').with_columns(pl.col('it_pop').fill_null(-1)))
    pool = pool.sort('it_pop', 'i', descending=[True, False]).group_by('cmc', 'creg', 'cloc', maintain_order=True).head(500)
    add = (short.join(pool, left_on=['mc', 'reg'], right_on=['cmc', 'creg']).filter(pl.col('i') != pl.col('a'))
           .join(msg, on=['u', 'i'], how='anti').join(res.select('q', 'i'), on=['q', 'i'], how='anti')
           .with_columns((pl.col('cloc') == pl.col('aloc')).alias('sl'))
           .sort('q', 'sl', 'it_pop', descending=[False, True, True]).group_by('q', maintain_order=True).head(K)
           .with_columns(pos=100 + pl.int_range(pl.len()).over('q')).select('q', 'i', 'pos'))
    res = pl.concat([res, add.with_columns(pl.col('pos').cast(res['pos'].dtype))])
res = res.sort('q', 'pos').group_by('q', maintain_order=True).head(K)
ans = res.group_by('q', maintain_order=True).agg(pl.col('i').cast(pl.String).str.join(' ').alias('item_ids'))
out = (raw.join(req.select('q', user_id='u', anchor_item_id='a'), on=['user_id', 'anchor_item_id'], how='left', maintain_order='left')
       .join(ans, on='q', how='left', maintain_order='left').select('request_id', pl.col('item_ids').fill_null('')))
out.write_csv(dst)
print(f'{dst}: {out.height} rows, total {time.time()-t0:.0f}s')
