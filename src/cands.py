"Кандидаты и признаки на момент C (только события с t < C)"
import time
import polars as pl
from common import *

# лимиты кандидатов
N_UH = 100      # уже смотрел но не писал
N_CV = 250      # ко-просмотры недавних объявлений пользователя
N_CVA = 60      # ко-просмотры опорного
N_POP = 80      # популярные в локации опорного
N_TREND = 40    # быстро набирающие просмотры там же
N_NEW = 30      # самые новые там же
N_REG = 30      # популярные в регионе
N_SRC = 30      # сколько недавних объявлений брать для ко-просмотров
N_TOTAL = 300   # сколько кандидатов получает ранкер


def rk(expr, by='q'):
    return expr.rank('ordinal', descending=True).over(by).cast(pl.Float32)


def item_stats(h: pl.LazyFrame, C: int, cat: pl.DataFrame) -> pl.DataFrame:
    "Популярность и свежесть объявлений"
    e, t = pl.col('e'), pl.col('t')
    w = lambda d: t >= C - d
    st = (h.filter(t.is_between(C - WINDOW, C, closed='left')).group_by('i').agg(
        pl.len().alias('it_n'), t.min().alias('first'), t.max().alias('last'),
        pl.col('u').filter(e == 2).n_unique().alias('it_m'), (e == 1).sum().alias('it_f'),
        ((e == 0) & w(3600)).sum().alias('it_v1h'), ((e == 0) & w(H6)).sum().alias('it_v6h'),
        ((e == 0) & w(DAY)).sum().alias('it_v1d'), ((e == 0) & w(3 * DAY)).sum().alias('it_v3d'),
        pl.col('u').filter((e == 2) & w(DAY)).n_unique().alias('it_m1d'),
        pl.col('u').filter((e == 2) & w(3 * DAY)).n_unique().alias('it_m3d'),
        ((e == 1) & w(DAY)).sum().alias('it_f1d')).collect(engine='streaming'))
    num = [c for c in st.columns if c.startswith('it_')]
    st = st.join(cat, on='i').with_columns(pl.col(num).cast(pl.Float32)).with_columns(
        ((C - pl.col('first')) / 3600).cast(pl.Float32).alias('it_age_h'),
        ((C - pl.col('last')) / 3600).cast(pl.Float32).alias('it_since_last_h')).drop('first', 'last')
    mc_rate = pl.col('it_m').sum().over('cmc') / pl.col('it_n').sum().over('cmc')
    st = st.with_columns(
        mc_rate.cast(pl.Float32).alias('mc_mr'),
        ((pl.col('it_m') + 20 * mc_rate) / (pl.col('it_n') + 20)).cast(pl.Float32).alias('it_mr'),
        (5 * pl.col('it_m1d') + 2 * pl.col('it_f1d') + 3 * pl.col('it_v6h') + pl.col('it_v1d')).alias('it_pop'),
        (pl.col('it_v1d') / pl.col('it_age_h').clip(1, 24)).alias('it_vph'),
        (pl.col('it_v1d') / (pl.col('it_v3d') + 1)).alias('it_trend'))
    L, R = ['cmc', 'cloc'], ['cmc', 'creg']
    return st.with_columns(
        rk(pl.col('it_pop'), L).alias('it_prk_loc'), rk(pl.col('it_pop'), R).alias('it_prk_reg'),
        rk(pl.col('it_vph'), L).alias('it_trk_loc'), rk(-pl.col('it_age_h'), L).alias('it_nrk_loc'),
        pl.len().over(L).cast(pl.Float32).alias('loc_size'))


def build(C: int, req: pl.DataFrame, cat: pl.DataFrame, ist: pl.DataFrame, hist: str = HIST, log=print) -> pl.DataFrame:
    "Возвращает кандидатов с признаками; cg_rk — место кандидата до ранкера"
    t0 = time.time()
    e, t = pl.col('e'), pl.col('t')
    users = req.select('u').unique()
    uall = (pl.scan_parquet(hist).filter(t < C).join(users.lazy(), on='u', how='semi')
            .select('u', 'i', 'e', 't').collect())
    messaged = uall.filter(e == 2).select('u', 'i').unique()  # по всей истории, а не за WINDOW
    uev = uall.filter(t >= C - WINDOW).join(cat, on='i'); del uall
    ui = uev.group_by('u', 'i').agg(
        pl.len().cast(pl.Float32).alias('uh_n'), (e == 1).any().cast(pl.Float32).alias('uh_fav'),
        (e == 2).any().alias('uh_msg'),
        ((C - t.max()) / 3600).cast(pl.Float32).alias('uh_since_h'), ((C - t.min()) / 3600).cast(pl.Float32).alias('uh_first_h'),
        (t // DAY).n_unique().cast(pl.Float32).alias('uh_days'),
        pl.col('cmc', 'creg').first())
    # история пользователя
    qs = req.select('q', 'u', 'a', 'mc', 'reg').join(ui, left_on=['u', 'mc', 'reg'], right_on=['u', 'cmc', 'creg'])
    qs = qs.with_columns(rk(-pl.col('uh_since_h')).alias('uh_rk'))
    c_uh = qs.filter((pl.col('i') != pl.col('a')) & ~pl.col('uh_msg') & (pl.col('uh_rk') <= N_UH)).select('q', 'i', 'uh_rk')
    
    # ко-просмотры: свежие, избранные и «написанные» источники весят больше
    s = (qs.filter((pl.col('uh_rk') <= N_SRC) | (pl.col('i') == pl.col('a')))
         .with_columns(((-pl.col('uh_since_h') / 24).exp() * (1 + pl.col('uh_fav') + 2 * pl.col('uh_msg').cast(pl.Float32)))
                       .clip(0.02).alias('sw'))
         .select('q', 'a', pl.col('i').alias('src'), 'sw', pl.col('uh_rk').alias('srk')))
    cv = covis(C, s.select(pl.col('src').alias('i')), active=cat)
    cv = (cv.join(ist.select(pl.col('i').alias('dst'), pl.col('it_n').alias('dn')), on='dst')
          .with_columns((pl.col('cv_s') / (pl.col('dn') + 10).sqrt()).cast(pl.Float32).alias('cv_cos')).drop('dn'))
    log(f'  covis {cv.height} {time.time()-t0:.0f}s')
    j = s.join(cv, on='src').filter(pl.col('dst') != pl.col('a'))
    cva = j.filter(pl.col('src') == pl.col('a')).select('q', pl.col('dst').alias('i'), pl.col('cv_n').alias('cva_n'),
        pl.col('cv_msg').alias('cva_msg'), pl.col('cv_near').alias('cva_near'), pl.col('cv_dec').alias('cva_dec'),
        pl.col('cv_s').alias('cva_s'), pl.col('cv_cos').alias('cva_cos'))
    cva = cva.with_columns(rk(pl.col('cva_cos')).alias('cva_rk'))
    cvu = j.group_by('q', pl.col('dst').alias('i')).agg(
        (pl.col('cv_s') * pl.col('sw')).sum().alias('cvu_s'), (pl.col('cv_cos') * pl.col('sw')).sum().alias('cvu_cos'),
        pl.col('cv_cos').max().alias('cvu_max'), pl.col('cv_msg').sum().alias('cvu_msg'),
        pl.col('cv_near').sum().alias('cvu_near'), pl.len().alias('cvu_nsrc'), pl.col('srk').min().alias('cvu_minsrk'))
    cvu = cvu.with_columns(rk(pl.col('cvu_cos')).alias('cvu_rk'), rk(pl.col('cvu_s')).alias('cvu_rk2'))
    del cv, j
    
    # популярное в локации и регионе
    def top(col, n, loc):
        key = ('aloc', 'cloc') if loc else ('reg', 'creg')
        return (req.select('q', 'a', 'mc', key[0])
                .join(ist.filter(pl.col(col) <= n).select('i', 'cmc', key[1]), left_on=['mc', key[0]], right_on=['cmc', key[1]])
                .filter(pl.col('i') != pl.col('a')).select('q', 'i'))
    cand = pl.concat([c_uh.select('q', 'i'), cvu.filter(pl.min_horizontal('cvu_rk', 'cvu_rk2') <= N_CV).select('q', 'i'),
                      cva.filter(pl.col('cva_rk') <= N_CVA).select('q', 'i'),
                      top('it_prk_loc', N_POP, True), top('it_trk_loc', N_TREND, True), top('it_nrk_loc', N_NEW, True),
                      top('it_prk_reg', N_REG, False)]).unique()
    cand = cand.join(req.select('q', 'u', 'a', 'mc', 'reg', 'aloc', 'ta'), on='q').join(messaged, on=['u', 'i'], how='anti')
    f = (cand.join(c_uh, on=['q', 'i'], how='left').join(cva, on=['q', 'i'], how='left')
         .join(cvu, on=['q', 'i'], how='left').join(ist, on='i')
         # сверяем с каталогом: атрибуты в событиях бывают устаревшими
         .filter((pl.col('cmc') == pl.col('mc')) & (pl.col('creg') == pl.col('reg'))).drop('cmc', 'creg'))
    del cand, cva, cvu
    
    # смешиваем источники взвешенной суммой обратных рангов
    rr = lambda c: (1 / (10 + pl.col(c).cast(pl.Float64).fill_null(1e9)))
    same = (pl.col('cloc') == pl.col('aloc')).cast(pl.Float64)
    f = f.with_columns((1.5 * rr('uh_rk') + 1.2 * rr('cvu_rk') + rr('cvu_rk2') + 0.3 * rr('cva_rk')
                        + same * (0.4 * rr('it_prk_loc') + 0.3 * rr('it_trk_loc') + 0.1 * rr('it_nrk_loc'))
                        + 0.2 * rr('it_prk_reg')).cast(pl.Float32).alias('cg_s'))
    f = f.with_columns(rk(pl.col('cg_s')).alias('cg_rk'), pl.len().over('q').cast(pl.Float32).alias('q_ncand'))
    f = f.filter(pl.col('cg_rk') <= N_TOTAL)
    # признаки
    uf = uev.group_by('u').agg(pl.len().alias('u_n'), (e == 2).sum().alias('u_m'), (t >= C - DAY).sum().alias('u_n1d'),
                               pl.col('cmc').n_unique().alias('u_nmc'),
                               ((C - t.filter(e == 2).max()) / 3600).alias('u_since_msg_h'))
    umr = uev.group_by('u', 'cmc', 'creg').agg(
        pl.len().alias('umr_n'), (e == 2).sum().alias('umr_m'), (e == 1).sum().alias('umr_f'),
        (t >= C - H6).sum().alias('umr_n6h'), (t >= C - DAY).sum().alias('umr_n1d'),
        pl.col('i').n_unique().alias('umr_ni'), pl.col('cloc').n_unique().alias('umr_nloc'))
    ul = uev.group_by('u', 'cmc', 'cloc').agg(pl.len().alias('ul_n'), ((t - C) / (2 * DAY)).exp().sum().alias('ul_dec'),
                                              (e == 2).sum().alias('ul_m'))
    anc = ist.select(pl.col('i').alias('a'), *[pl.col(c).alias('a_' + c[3:]) for c in ('it_n', 'it_m', 'it_v1d', 'it_age_h', 'it_pop')])
    f = (f.join(ui.drop('uh_msg', 'cmc', 'creg'), on=['u', 'i'], how='left').join(anc, on='a', how='left')
         .join(uf, on='u', how='left').join(umr, left_on=['u', 'mc', 'reg'], right_on=['u', 'cmc', 'creg'], how='left')
         .join(ul, left_on=['u', 'mc', 'cloc'], right_on=['u', 'cmc', 'cloc'], how='left'))
    f = f.with_columns(
        same.alias('same_loc'), ((C - pl.col('ta')) / 3600).alias('anchor_age_h'),
        (pl.col('ul_n').fill_null(0) / pl.col('umr_n')).alias('ul_share'),
        (pl.col('it_pop') / (pl.col('a_pop') + 1)).alias('pop_vs_anchor'),
        (pl.col('it_age_h') - pl.col('a_age_h')).alias('age_vs_anchor'),
        *[(pl.col(c) / (pl.col(c).max().over('q') + 1e-6)).alias(c + '_rel') for c in ('cva_cos', 'cvu_cos', 'cvu_s', 'ul_dec', 'it_pop')],
        rk(pl.col('it_pop')).alias('q_pop_rk'), rk(pl.col('it_mr')).alias('q_mr_rk'), rk(-pl.col('it_age_h')).alias('q_age_rk'))
    f = f.drop('ta', 'cloc', 'aloc', 'mc', 'reg')
    keys = {'q', 'i', 'u', 'a'}
    f = f.with_columns(pl.col([c for c in f.columns if c not in keys]).cast(pl.Float32))
    log(f'  cands {f.shape} {time.time()-t0:.0f}s')
    return f


NON_FEATURES = {'q', 'i', 'u', 'a', 'target', 'cut'}
