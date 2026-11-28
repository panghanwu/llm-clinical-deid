import time
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path

import pyarrow.parquet as pq
import tyro
from tqdm import tqdm

from pipeline import Tally, finish, prepare, to_table
from records import count_records, iter_batches


@dataclass
class Args:
    input: Path
    """Input .txt file, directory of .txt files, .csv, or .parquet."""
    output: Path = Path('runs')
    """Output directory; writes <input name>-deid.parquet, overwritten on each run."""
    text_column: str = 'text'
    id_column: str | None = None
    """Column used as record_id; row index if not given."""
    keep_columns: tuple[str, ...] = ()
    """Extra input columns copied to output (ignored with --masked-only)."""
    encoding: str = 'utf-8'
    """Input text encoding (e.g. cp950 for CSV)."""
    batch_size: int = 1024
    """Records per batch (also parquet row group)."""
    masked_only: bool = False
    """Output only source_sha256 and masked_text."""
    tqdm_off: bool = False
    """One log line per batch instead of a progress bar."""


def process(text: str) -> dict:
    start = time.perf_counter()
    row = finish(prepare(text, 'template', max_chars=0), 'template')  # max_chars only applies to LLM input
    if row['error'] is not None:
        # No record_id or message: either may contain PII
        tqdm.write(f'error {row["source_sha256"][:12]}: {row["error"].split(":", 1)[0]}')
    row['elapsed_s'] = time.perf_counter() - start
    return row


args = tyro.cli(Args)
args.output.mkdir(parents=True, exist_ok=True)
out_path = args.output / f'{args.input.stem}-deid.parquet'
n_records = count_records(args.input, args.text_column, args.encoding)
print(f'input   {args.input} ({n_records:,} records)')
print(f'output  {out_path}', flush=True)

writer = None
tally = Tally()
bar = tqdm(total=n_records, unit='rec', dynamic_ncols=True, disable=args.tqdm_off)
run_start = time.perf_counter()

try:
    for batch in iter_batches(args.input, args.text_column, args.id_column, args.keep_columns, args.encoding, args.batch_size):
        rows = [process(t) for t in batch['text'].to_pylist()]
        tally.add_rows(rows)
        table = to_table(rows, batch, 'template', None, args.keep_columns, args.masked_only)
        if writer is None:
            writer = pq.ParquetWriter(out_path, table.schema)
        writer.write_table(table)

        bar.update(len(rows))
        bar.set_postfix(errors=tally.errors.total())
        if args.tqdm_off:
            print(tally.progress(n_records), flush=True)
finally:
    bar.close()
    # Always close, so the parquet footer is written
    if writer is not None:
        writer.close()

elapsed = time.perf_counter() - run_start
print(f'done: {tally.n:,} records in {timedelta(seconds=round(elapsed))} ({tally.n / elapsed:.2f} rec/s) -> {out_path if writer else "no output"}')
print(tally.summary())
