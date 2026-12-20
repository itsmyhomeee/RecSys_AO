"Сжимает историю: время в секундах, тип события числом (0 — просмотр, 1 — избранное, 2 — сообщение)"
import polars as pl

h = pl.scan_parquet('history.parquet')
et = pl.col('event_type').replace_strict({'view': 0, 'favorite': 1, 'first_text_message': 2}, return_dtype=pl.Int8)
out = h.select(
    pl.col('user_id').alias('u'),
    pl.col('item_id').alias('i'),
    et.alias('e'),
    (pl.col('event_time_offset_us') // 1_000_000).cast(pl.Int32).alias('t'),
    pl.col('microcat_id').alias('mc'),
    pl.col('location_id').alias('loc'),
    pl.col('region_id').alias('reg'),
)
out.sink_parquet('work/hist.parquet')
print('done')
