"Эмбеддинги объявлений iALS за 14 дней до C и признаки близости по ним"
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
import sys, time
import numpy as np, polars as pl, scipy.sparse as sp
from common import *

DIM, ITERS, DAYS, MIN_USERS = 48, 4, 14, 4

def train(C: int, path: str):
    from implicit.cpu.als import AlternatingLeastSquares
    t0 = time.time()
    x = (pl.scan_parquet(HIST).filter(pl.col('t').is_between(C - DAYS * DAY, C, closed='left'))
         .group_by('u', 'i').agg(pl.col('e').max(), pl.len().alias('n')).collect(engine='streaming'))
    x = x.filter(pl.len().over('i') >= MIN_USERS).filter(pl.len().over('u').is_between(2, 3000))
    items = x['i'].unique().sort(); users = x['u'].unique().sort()
    r = users.search_sorted(x['u']).to_numpy(); c = items.search_sorted(x['i']).to_numpy()
    w = x.select((1 + pl.col('n').log1p() + 2 * pl.col('e')).cast(pl.Float32)).to_series().to_numpy()
    m = sp.csr_matrix((w, (r, c)), shape=(len(users), len(items)), dtype=np.float32); del x, r, c, w
    print(f'  als {m.shape} nnz {m.nnz} {time.time()-t0:.0f}s', flush=True)
    als = AlternatingLeastSquares(factors=DIM, iterations=ITERS, regularization=0.05, alpha=5, num_threads=14, random_state=1)
    als.fit(m, show_progress=False)
    v = als.item_factors
    v = v / (np.linalg.norm(v, axis=1, keepdims=True) + 1e-9)
    np.save(path + '_i.npy', items.to_numpy()); np.save(path + '_v.npy', v.astype(np.float32))
    print(f'  als done {time.time()-t0:.0f}s', flush=True)


def add_features(f: pl.DataFrame, C: int, path: str, cat: pl.DataFrame, hist: str = HIST) -> pl.DataFrame:
    "Добавляет косинусную близость к опорному объявлению и к профилю пользователя"
    ids, V = np.load(path + '_i.npy'), np.load(path + '_v.npy', mmap_mode='r')

    def idx(s):
        s = s.to_numpy(); p = np.minimum(np.searchsorted(ids, s), len(ids) - 1)
        return np.where(ids[p] == s, p, -1)

    rq = f.select('q', 'u', 'a').unique().sort('q').with_row_index('row')
    at = cat.rename({'i': 'a'}).select('a', 'cmc', 'creg')
    p = (pl.scan_parquet(hist).filter(pl.col('t').is_between(C - WINDOW, C, closed='left'))
         .join(rq.lazy().select('u').unique(), on='u', how='semi')
         .group_by('u', 'i').agg(pl.col('t').max(), pl.col('e').max()).collect().join(cat.select('i', 'cmc', 'creg'), on='i'))
    p = rq.join(at, on='a').join(p, on=['u', 'cmc', 'creg'])
    pi = idx(p['i'])
    w = (np.exp((p['t'].to_numpy() - C) / (2 * DAY)) * (1 + p['e'].to_numpy()) + 1e-3).astype(np.float32) * (pi >= 0)
    P = np.asarray(sp.csr_matrix((w, (p['row'].to_numpy(), np.arange(len(pi)))), shape=(rq.height, len(pi))) @ V[np.maximum(pi, 0)])
    P /= np.linalg.norm(P, axis=1, keepdims=True) + 1e-9
    ai = idx(rq['a']); A = np.where((ai >= 0)[:, None], V[np.maximum(ai, 0)], 0)
    row = f.select('q').join(rq.select('q', 'row'), on='q', how='left', maintain_order='left')['row'].to_numpy()
    ci = idx(f['i']); su = np.empty(len(ci), np.float32); sa = np.empty(len(ci), np.float32)
    for s in range(0, len(ci), 500_000):
        b = slice(s, s + 500_000); v = V[np.maximum(ci[b], 0)]
        su[b] = (v * P[row[b]]).sum(1); sa[b] = (v * A[row[b]]).sum(1)
    su[ci < 0] = np.nan; sa[(ci < 0) | (ai[row] < 0)] = np.nan
    f = f.with_columns(pl.Series('emb_user', su).fill_nan(None), pl.Series('emb_anchor', sa).fill_nan(None))
    return f.with_columns(
        pl.col('emb_user').rank('ordinal', descending=True).over('q').cast(pl.Float32).alias('emb_user_rk'),
        pl.col('emb_anchor').rank('ordinal', descending=True).over('q').cast(pl.Float32).alias('emb_anchor_rk'))


if __name__ == '__main__':
    cat = catalog()
    for d in map(int, sys.argv[1:]):
        if not os.path.exists(f'work/emb_{d}_v.npy'):
            train(-d * DAY, f'work/emb_{d}')
        if d > 0:
            f = pl.read_parquet(f'work/set_{d}.parquet')
            f = f.drop([c for c in f.columns if c.startswith('emb_')])
            add_features(f, -d * DAY, f'work/emb_{d}', cat).write_parquet(f'work/set_{d}.parquet')
            print('features added', d, flush=True)
