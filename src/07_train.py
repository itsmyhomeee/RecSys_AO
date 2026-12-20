"Обучение ранкера на старых отсечках и проверка на −1 дне: python 07_train.py 2,3,4,5"
import polars as pl, numpy as np, lightgbm as lgb, time, sys, zlib
from metrics import ndcg_recall
from cands import NON_FEATURES

PARAMS = dict(objective='lambdarank', learning_rate=0.04, num_leaves=63, min_data_in_leaf=200, feature_fraction=0.5,
              bagging_fraction=0.8, bagging_freq=1, lambda_l2=5.0, lambdarank_truncation_level=20, verbose=-1, num_threads=12, seed=1)


def load_train(cuts, neg=0.5):
    "Берёт запросы, где среди кандидатов есть цель, и долю neg негативов"
    fs = []
    for d in cuts:
        f = pl.scan_parquet(f'work/set_{d}.parquet').filter(pl.col('target').max().over('q') == 1)
        f = f.filter((pl.col('target') == 1) | (pl.struct('q', 'i').hash(7) % 1000 < neg * 1000))
        fs.append(f.with_columns(pl.col('q').cast(pl.Int64) + d * 10_000_000).collect())
    return pl.concat(fs).sort('q')


def to_x(f, feats):
    return f.select(pl.col(feats).cast(pl.Float32)).to_numpy()


def fit(tr, feats, rounds, **kw):
    grp = tr.group_by('q', maintain_order=True).len()['len'].to_numpy()
    ds = lgb.Dataset(to_x(tr, feats), tr['target'].to_numpy(), group=grp, feature_name=feats)
    return lgb.train({**PARAMS, **kw}, ds, num_boost_round=rounds)


if __name__ == '__main__':
    t0 = time.time()
    cuts = [int(x) for x in sys.argv[1].split(',')]
    tr = load_train(cuts); feats = [c for c in tr.columns if c not in NON_FEATURES]
    print(len(feats), 'feats; rows', tr.height, 'groups', tr['q'].n_unique(), flush=True)
    m = fit(tr, feats, 500); m.save_model('work/lgb_val.txt'); del tr
    print('trained', round(time.time() - t0), flush=True)
    va = pl.read_parquet('work/set_1.parquet'); tgv = pl.read_parquet('work/tg_1.parquet'); X = to_x(va, feats)
    ids = va.select('q', 'i')
    print('candgen order NDCG@10', ndcg_recall(va.select('q', 'i', score=pl.col('cg_s')), tgv, 10))
    
    for nr in (100, 200, 300, 400, 500):
        p = ids.with_columns(pl.Series('score', m.predict(X, num_iteration=nr)))
        (nd, rc), (_, r100) = ndcg_recall(p, tgv, 10), ndcg_recall(p, tgv, 100)
        print(f'iters {nr}: NDCG@10 {nd:.4f} Recall@10 {rc:.4f} Recall@100 {r100:.4f}', flush=True)
    imp = sorted(zip(feats, m.feature_importance('gain')), key=lambda x: -x[1]); tot = sum(b for _, b in imp)
    print([(a, round(float(100 * b / tot), 1)) for a, b in imp[:25]])
