"Делит историю на части по пользователям, чтобы ко-просмотры помещались в память."
import polars as pl
NB = 16
h = pl.scan_parquet('work/hist.parquet').select('u', 'i', 'e', 't', 'mc', 'reg')
for b in range(NB):
    (h.filter((pl.col('u').hash(seed=1) % NB) == b).sort(['u', 't'])
       .collect(engine='streaming').write_parquet(f'work/hb_{b:02d}.parquet'))
    print(b, flush=True)
