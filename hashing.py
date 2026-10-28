import hashlib
from dataclasses import dataclass
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import tyro

from records import iter_batches


def hash_text(text: str | None) -> str:
    # Hash definition: strip -> UTF-8 -> SHA-256 hexdigest; no other normalization
    return hashlib.sha256((text or '').strip().encode('utf-8')).hexdigest()


@dataclass
class Args:
    input: Path
    """Input .txt file, directory of .txt files, .csv, or .parquet."""
    output: Path
    """Output .parquet with record_id and source_sha256."""
    text_column: str = 'text'
    id_column: str | None = None
    """Column used as record_id; row index if not given."""
    encoding: str = 'utf-8'
    """CSV encoding (e.g. cp950)."""
    batch_size: int = 1024


# Guarded because run.py imports hash_text from this module
if __name__ == '__main__':
    args = tyro.cli(Args)
    schema = pa.schema([('record_id', pa.string()), ('source_sha256', pa.string())])

    with pq.ParquetWriter(args.output, schema) as writer:
        for batch in iter_batches(args.input, args.text_column, args.id_column, encoding=args.encoding, batch_size=args.batch_size):
            hashes = [hash_text(t) for t in batch['text'].to_pylist()]
            writer.write_table(pa.table({'record_id': batch['record_id'], 'source_sha256': pa.array(hashes, pa.string())}))
