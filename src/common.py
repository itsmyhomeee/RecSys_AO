"""Общие функции: каталог, имитация запросов, целевые объявления, ко-просмотры.

C — момент запроса в секундах: признаки считаются по событиям t < C, цели лежат в [C, C + 24 ч).
Колонки: q — запрос, u — пользователь, a — опорное объявление, i — объявление, e — тип события, t — время,
mc / reg / loc — микрокатегория, регион, локация (с префиксом c — по каталогу).
"""
import polars as pl

DAY = 86400
H6 = 6 * 3600
WINDOW = 21 * DAY  # одинаковая глубина истории для всех отсечек, иначе признаки несравнимы
HIST = 'work/hist.parquet'
NB = 16


def catalog() -> pl.DataFrame:
    """Активные объявления. Без региона они не подходят ни к одному запросу"""
    return (pl.read_parquet('catalog.parquet')
            .rename({'item_id': 'i', 'microcat_id': 'cmc', 'location_id': 'cloc', 'region_id': 'creg'})
            .filter(pl.col('creg').is_not_null()))


def bucket(b: int) -> pl.LazyFrame:
    return pl.scan_parquet(f'work/hb_{b:02d}.parquet')


def make_requests(h: pl.LazyFrame, C: int, cat: pl.DataFrame) -> pl.DataFrame:
    """Повторяет правило из requests_extra: последний просмотр пользователя
    в каждой паре (микрокатегория, регион) за 6 часов до C"""
    v = (h.filter((pl.col('e') == 0) & pl.col('t').is_between(C - H6, C, closed='left'))
         .select('u', 'i', 't', 'mc', 'reg').collect())
    v = v.sort('t', 'i').group_by('u', 'mc', 'reg', maintain_order=True).last().join(cat, on='i')
    return with_q(v.select('u', pl.col('i').alias('a'), pl.col('t').alias('ta')), cat)


def with_q(r: pl.DataFrame, cat: pl.DataFrame) -> pl.DataFrame:
    """Добавляет атрибуты опорного объявления и номер запроса q."""
    return (r.join(cat.rename({'i': 'a', 'cmc': 'mc', 'creg': 'reg', 'cloc': 'aloc'}), on='a')
            .unique(['u', 'a']).sort('u', 'a').with_row_index('q'))


def make_targets(h: pl.LazyFrame, req: pl.DataFrame, C: int, cat: pl.DataFrame) -> pl.DataFrame:
    """Допустимые объявления, по которым пользователь впервые написал в [C, C + 24 ч)."""
    m = h.filter(pl.col('e') == 2)
    fut = m.filter(pl.col('t').is_between(C, C + DAY, closed='left')).select('u', 'i').unique().collect()
    before = m.filter(pl.col('t') < C).select('u', 'i').unique().collect()
    fut = fut.join(before, on=['u', 'i'], how='anti').join(cat, on='i')
    return (req.select('q', 'u', 'a', 'mc', 'reg')
            .join(fut, left_on=['u', 'mc', 'reg'], right_on=['u', 'cmc', 'creg'])
            .filter(pl.col('i') != pl.col('a')).select('q', 'i'))


def covis(C: int, sources: pl.DataFrame, active: pl.DataFrame, K=40, max_dt=3 * DAY, topn=300) -> pl.DataFrame:
    """Ко-просмотры src -> dst: один пользователь открыл оба объявления в пределах
    K событий и max_dt секунд. Каждый пользователь учитывается в паре один раз"""
    src = sources.select(pl.col('i').alias('src')).unique()
    act = active.select(pl.col('i').alias('dst'))
    parts = []
    for b in range(NB):
        # подряд идущие события по одному объявлению схлопываем, оставляя самое сильное
        ev = (bucket(b).filter(pl.col('t').is_between(C - WINDOW, C, closed='left'))
              .sort('u', 'mc', 'reg', 't')
              .with_columns(pl.struct('u', 'mc', 'reg', 'i').rle_id().alias('r'))
              .group_by('r', maintain_order=True)
              .agg(pl.col('u', 'i', 'mc', 'reg').first(), pl.col('e').max(), pl.col('t').last()).drop('r').collect())
        is_src = ev['i'].is_in(src['src'].implode())
        ev = ev.with_columns(is_src.alias('s'))
        prs = []
        for k in range(1, K + 1):
            p = (pl.concat([ev, ev.select(pl.all().shift(-k).name.suffix('_2'))], how='horizontal').lazy()
                 .filter((pl.col('s') | pl.col('s_2')) & (pl.col('u') == pl.col('u_2')) & (pl.col('mc') == pl.col('mc_2')) &
                         (pl.col('reg') == pl.col('reg_2')) & (pl.col('i') != pl.col('i_2')) &
                         ((pl.col('t_2') - pl.col('t')) < max_dt))
                 .with_columns((((pl.col('t_2') - pl.col('t')) < 3600) & pl.lit(k <= 5)).alias('near')).collect())
            for s, d in (('', '_2'), ('_2', '')):
                prs.append(p.filter(pl.col('s' + s)).select(
                    'u', pl.col('i' + s).alias('src'), pl.col('i' + d).alias('dst'),
                    pl.col('e' + d).alias('ed'), pl.col('t' + d).alias('td'), 'near'))
        pr = pl.concat(prs).lazy().group_by('u', 'src', 'dst').agg(pl.col('ed', 'td', 'near').max())
        parts.append(pr.group_by('src', 'dst').agg(
            pl.len().alias('cv_n'),
            (pl.col('ed') == 2).sum().alias('cv_msg'),
            (pl.col('ed') == 1).sum().alias('cv_fav'),
            pl.col('near').sum().alias('cv_near'),
            ((pl.col('td') - C) / (3 * DAY)).exp().sum().cast(pl.Float32).alias('cv_dec')).collect())
        del ev, prs, pr
    cv = (pl.concat(parts).lazy().group_by('src', 'dst').agg(pl.all().sum())
          .join(act.lazy(), on='dst', how='semi')
          .with_columns((pl.col('cv_n') + 2 * pl.col('cv_fav') + 4 * pl.col('cv_msg')
                         + 2 * pl.col('cv_dec') + pl.col('cv_near')).cast(pl.Float32).alias('cv_s'))
          .collect())
    return cv.sort('cv_s', descending=True).group_by('src', maintain_order=True).head(topn)
