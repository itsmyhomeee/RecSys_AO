import numpy as np, polars as pl


def per_request(pred: pl.DataFrame, tg: pl.DataFrame, k=10) -> pl.DataFrame:
    "NDCG@k и Recall@k по запросам с непустым R_q. Если цели не найдены, запрос получает 0"
    p = (pred.with_columns(pl.col('score').rank('ordinal', descending=True).over('q').alias('pos'))
         .filter(pl.col('pos') <= k).join(tg, on=['q', 'i'], how='semi'))
    g = p.group_by('q').agg((1 / (pl.col('pos') + 1).log(2)).sum().alias('dcg'), pl.len().alias('hits'))
    x = tg.group_by('q').len('nt').join(g, on='q', how='left').fill_null(0)
    idcg = np.cumsum(1 / np.log2(np.arange(2, k + 2)))[np.minimum(x['nt'].to_numpy(), k) - 1]
    return x.select('q', ndcg=pl.col('dcg') / pl.Series(idcg), recall=pl.col('hits') / pl.col('nt'))


def ndcg_recall(pred, tg, k=10):
    x = per_request(pred, tg, k)
    return float(x['ndcg'].mean()), float(x['recall'].mean())
