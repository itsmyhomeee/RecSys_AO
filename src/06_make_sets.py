"Размеченные выборки для отсечек −1, −2, ... дней: python 06_make_sets.py 1 2 3"
import polars as pl, sys, time
from common import *
from cands import build, item_stats

cat = catalog(); h = pl.scan_parquet(HIST)

for d in map(int, sys.argv[1:]):
    t0 = time.time(); C = -d * DAY
    req = make_requests(h, C, cat); tg = make_targets(h, req, C, cat)
    rq = req.join(tg.select('q').unique(), on='q', how='semi')
    f = build(C, rq, cat, item_stats(h, C, cat), log=lambda s: None)
    f = f.join(tg.with_columns(pl.lit(1, pl.Int8).alias('target')), on=['q', 'i'], how='left').with_columns(pl.col('target').fill_null(0))
    f.write_parquet(f'work/set_{d}.parquet'); tg.write_parquet(f'work/tg_{d}.parquet')
    nt = tg.group_by('q').len('nt')
    rec = lambda k: (lambda x: (x['h'] / x['nt']).mean())(
        nt.join(f.filter(pl.col('cg_rk') <= k).group_by('q').agg(pl.col('target').sum().alias('h')), on='q', how='left').fill_null(0))
    
    print(f'-{d}d: {req.height} requests, {rq.height} with targets, {f.height/rq.height:.0f} cands/q | candgen recall '
          + ' '.join(f'@{k} {rec(k):.4f}' for k in (10, 50, 100, 200, 300)) + f' | {time.time()-t0:.0f}s', flush=True)
