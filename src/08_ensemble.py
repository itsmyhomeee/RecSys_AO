"Сравнение одиночных моделей и ансамблей на отсечке −1 день"
import importlib, polars as pl, numpy as np, time
from metrics import ndcg_recall, per_request
from cands import NON_FEATURES


T = importlib.import_module('07_train')
tr = T.load_train([2, 3, 4, 5]); feats = [c for c in tr.columns if c not in NON_FEATURES]
va = pl.read_parquet('work/set_1.parquet'); tg = pl.read_parquet('work/tg_1.parquet'); X = T.to_x(va, feats)
uq = va.select('q', 'u').unique()
S = {}
cfg = {'lr1': (400, {}), 'lr2': (400, dict(seed=2, num_leaves=31)), 'lr3': (400, dict(seed=3, lambdarank_truncation_level=40)),
       'bin': (400, dict(objective='binary')), 'xe': (400, dict(objective='rank_xendcg'))}

for k, (n, kw) in cfg.items():
    s = T.fit(tr, feats, n, **kw).predict(X, raw_score=True)
    d = va.select('q', s=pl.Series(s)).with_columns(((pl.col('s') - pl.col('s').mean().over('q')) / (pl.col('s').std().over('q') + 1e-9)))
    S[k] = d['s'].to_numpy()
    print(k, [round(v, 4) for v in ndcg_recall(va.select('q', 'i', score=pl.Series(s)), tg, 10)], flush=True)
    
for b in (['lr1', 'lr2', 'lr3'], ['lr1', 'bin'], ['lr1', 'xe'], ['lr1', 'lr2', 'bin', 'xe'], list(S)):
    p = va.select('q', 'i', score=pl.Series(sum(S[k] for k in b)))
    print('+'.join(b), [round(v, 4) for v in ndcg_recall(p, tg, 10)], 'R@100', round(ndcg_recall(p, tg, 100)[1], 4), flush=True)
    
x = per_request(p, tg, 10).join(uq, on='q').group_by('u').agg(pl.col('ndcg').sum(), pl.len())
a, n = x['ndcg'].to_numpy(), x['len'].to_numpy(); rng = np.random.default_rng(0)
bs = [(lambda j: a[j].sum() / n[j].sum())(rng.integers(0, len(a), len(a))) for _ in range(1000)]

print('95% CI of the last blend', np.percentile(bs, [2.5, 97.5]).round(4))
