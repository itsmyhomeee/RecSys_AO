"Метрики для SOLUTION - обучение на 2−5 днях, проверка на −1 дне"
import importlib, polars as pl, numpy as np
from common import *
from metrics import per_request, ndcg_recall
from cands import NON_FEATURES, item_stats


T = importlib.import_module('07_train')
tr = T.load_train([2, 3, 4, 5]); feats = [c for c in tr.columns if c not in NON_FEATURES]
va = pl.read_parquet('work/set_1.parquet'); tg = pl.read_parquet('work/tg_1.parquet')
cfg = dict(seed=2, num_leaves=31); pos = pl.col
show = lambda n, s: print(f'{n}: NDCG@10 {ndcg_recall(va.select("q","i",score=s),tg,10)[0]:.4f} R@10 {ndcg_recall(va.select("q","i",score=s),tg,10)[1]:.4f} R@100 {ndcg_recall(va.select("q","i",score=s),tg,100)[1]:.4f}', flush=True)

for c in ('it_pop', 'uh_rk', 'cva_rk', 'cvu_rk'):
    show('baseline ' + c, (pos(c) if c == 'it_pop' else -pos(c)).fill_null(-1e9))
show('candgen blend', pos('cg_s'))
m = T.fit(tr, feats, 400, **cfg); s = pl.Series(m.predict(T.to_x(va, feats))); show('final', s)
p = va.select('q', 'i', score=s); x = per_request(p, tg).join(va.select('q', 'u').unique(), on='q', how='left')
g = x.with_columns(pl.col('u').fill_null(0)).group_by('u').agg(pl.col('ndcg').sum(), pl.len()); a, n = g['ndcg'].to_numpy(), g['len'].to_numpy()
rng = np.random.default_rng(0); bs = [(lambda j: a[j].sum() / n[j].sum())(rng.integers(0, len(a), len(a))) for _ in range(1000)]
print('95% CI', np.percentile(bs, [2.5, 97.5]).round(4))

ist = item_stats(pl.scan_parquet(HIST), -DAY, catalog()).select('i')
known = tg.join(ist, on='i', how='semi')
c = tg.group_by('q').len('nt').join(known.group_by('q').len('k'), on='q', how='left').fill_null(0)
print('targets with any event before C (mean per request)', round((c['k'] / c['nt']).mean(), 4))
print('only reachable targets: NDCG@10, R@10', ndcg_recall(p, known, 10), 'R@100 candgen', ndcg_recall(va.select('q', 'i', score='cg_s'), known, 100)[1])
noseen = [f for f in feats if not f.startswith(('emb_',))]
for name, fs in (('no embeddings', noseen), ('no user-item history', [f for f in feats if not f.startswith('uh_')])):
    show(name, pl.Series(T.fit(tr, fs, 400, **cfg).predict(T.to_x(va, fs))))
