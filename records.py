from pathlib import Path
from typing import Iterator

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq


def iter_batches(
    path: Path,
    text_column: str = 'text',
    id_column: str | None = None,
    keep_columns: tuple[str, ...] = (),
    encoding: str = 'utf-8',
    batch_size: int = 64,
) -> Iterator[pa.Table]:
    """
    Stream any supported source as tables with columns: record_id, text, keep:<name> for each keep column.
    Text is stripped; record_id falls back to file path (txt) or row index (csv/parquet).
    """
    path = Path(path)
    if path.is_dir() or path.suffix == '.txt':
        files = sorted(path.rglob('*.txt')) if path.is_dir() else [path]
        for i in range(0, len(files), batch_size):
            chunk = files[i:i + batch_size]
            yield pa.table({
                'record_id': [str(f.relative_to(path)) if path.is_dir() else f.name for f in chunk],
                'text': [f.read_text(encoding=encoding).strip() for f in chunk],
            })
        return

    columns = list(dict.fromkeys([text_column, *([id_column] if id_column else []), *keep_columns]))
    if path.suffix == '.csv':
        # Read everything as string so IDs keep leading zeros
        chunks = (
            pa.Table.from_pandas(df[columns], preserve_index=False).cast(pa.schema([(c, pa.string()) for c in columns]))
            for df in pd.read_csv(path, usecols=columns, dtype=str, encoding=encoding, chunksize=batch_size)
        )
    elif path.suffix == '.parquet':
        chunks = (pa.Table.from_batches([b]) for b in pq.ParquetFile(path).iter_batches(batch_size, columns=columns))
    else:
        raise ValueError(f'Unsupported input: {path}')

    offset = 0
    for table in chunks:
        n = table.num_rows
        record_id = table[id_column].cast(pa.string()) if id_column else pa.array([str(offset + j) for j in range(n)])
        text = pa.array([(t or '').strip() for t in table[text_column].to_pylist()], pa.string())
        yield pa.table(
            [record_id, text, *(table[c] for c in keep_columns)],
            names=['record_id', 'text', *(f'keep:{c}' for c in keep_columns)],  # prefixed so an input column named text or record_id can be kept
        )
        offset += n


def count_records(path: Path, text_column: str = 'text', encoding: str = 'utf-8') -> int:
    """Number of records iter_batches yields; a CSV is read once, other sources are near free."""
    path = Path(path)
    if path.is_dir():
        return sum(1 for _ in path.rglob('*.txt'))
    if path.suffix == '.txt':
        return 1
    if path.suffix == '.csv':
        # Parsed, not line-counted, since quoted fields may span lines
        return sum(len(df) for df in pd.read_csv(path, usecols=[text_column], dtype=str, encoding=encoding, chunksize=100_000))
    if path.suffix == '.parquet':
        return pq.ParquetFile(path).metadata.num_rows
    raise ValueError(f'Unsupported input: {path}')
