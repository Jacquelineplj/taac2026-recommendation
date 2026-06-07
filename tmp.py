import pyarrow.parquet as pq
import pyarrow as pa
from pathlib import Path

src = Path('/Users/panpanlj/Desktop/有趣的项目/tencent-competition-2026/data')
dst = src / 'rg_split'
dst.mkdir(exist_ok=True)

for f in src.glob('*.parquet'):
    table = pq.read_table(f)
    rows_per_rg = max(1, table.num_rows // 10)
    pq.write_table(
        table,
        dst / f.name,
        row_group_size=rows_per_rg,
    )
print('done')