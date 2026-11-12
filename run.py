import os
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import timedelta
from functools import partial
from pathlib import Path
from typing import Literal

import pyarrow.parquet as pq
import tyro
from dotenv import load_dotenv
from tqdm import tqdm

from deid import split_text
from llm import extract_spans
from pipeline import Mode, Tally, describe_error, finish, prepare, to_table
from prompt import cook_pii_model, cook_system_prompt
from records import count_records, iter_batches

# Project .env (LITELLM_HOST, LITELLM_API_KEY, LITELLM_MODEL); variables already set in the shell take precedence
load_dotenv(Path(__file__).parent / '.env')


@dataclass
class Args:
    input: Path
    """Input .txt file, directory of .txt files, .csv, or .parquet."""
    output: Path = Path('runs')
    """Output directory; writes <input name>-deid.parquet, overwritten on each run."""
    mode: Mode = 'premask'
    """premask: template masks first, LLM reads masked text; union: both read raw text, spans merged; template / llm: single stage only."""
    text_column: str = 'text'
    id_column: str | None = None
    """Column used as record_id; row index if not given."""
    keep_columns: tuple[str, ...] = ()
    """Extra input columns copied to output (ignored with --masked-only)."""
    encoding: str = 'utf-8'
    """Input text encoding (e.g. cp950 for CSV)."""
    model: str = os.environ.get('LITELLM_MODEL', 'gpt-oss-120b')
    """model_name in the LiteLLM proxy config; defaults to LITELLM_MODEL from the project .env or the shell."""
    litellm_host: str = os.environ.get('LITELLM_HOST', 'http://127.0.0.1:4000')
    """LiteLLM proxy URL; defaults to LITELLM_HOST from the project .env or the shell."""
    litellm_api_key: str | None = None  # None so --help never prints the key
    """LiteLLM API key; defaults to LITELLM_API_KEY from the project .env or the shell."""
    reasoning_effort: Literal['low', 'medium', 'high'] | None = 'low'
    timeout: float = 300
    """Seconds per LLM request attempt (the client retries twice); records still timing out get an error."""
    max_chars: int = 8000
    """Longer texts go to the LLM in overlapping segments; spans from all segments are masked across the whole text."""
    workers: int = 8
    """Concurrent LLM requests."""
    batch_size: int = 64
    """Records per batch (also parquet row group)."""
    masked_only: bool = False
    """Output only source_sha256 and masked_text."""
    tqdm_off: bool = False
    """Print one line per batch instead of a tqdm progress bar, e.g. when logging to a file."""


args = tyro.cli(Args)
try:
    split_text('x' * (args.max_chars + 1), args.max_chars)  # fail now rather than on every long record
except ValueError as e:
    raise SystemExit(f'--max-chars: {e}')
use_llm = args.mode != 'template'
api_key = args.litellm_api_key or os.environ.get('LITELLM_API_KEY')
if use_llm and not api_key:
    raise SystemExit('LITELLM_API_KEY is not set; add it to the project .env or pass --litellm-api-key')

output_model = cook_pii_model()
extract = partial(
    extract_spans,
    sys_prompt=cook_system_prompt(output_model),
    output_model=output_model,
    model=f'litellm_proxy/{args.model}',  # SDK prefix for the proxy; the proxy routes by model_name
    api_base=args.litellm_host,
    api_key=api_key,
    reasoning_effort=args.reasoning_effort,
    timeout=args.timeout,
)


def process(text: str) -> dict:
    start = time.perf_counter()
    p = prepare(text, args.mode, args.max_chars)
    segment_spans, error = None, None
    if p.segments:
        try:
            # Segments run one after another
            segment_spans = [extract(s) for s in p.segments]
        except Exception as e:
            error = describe_error(e)
    row = finish(p, args.mode, segment_spans, error)
    if row['error'] is not None:
        # Hash prefix and type only: record_id may be an MRN, and messages may echo model output with PII
        tqdm.write(f'error {p.sha256[:12]}: {row["error"].split(":", 1)[0]}')
    row['elapsed_s'] = time.perf_counter() - start
    bar.update(1)
    return row


args.output.mkdir(parents=True, exist_ok=True)
out_path = args.output / f'{args.input.stem}-deid.parquet'
n_records = count_records(args.input, args.text_column, args.encoding)
print(f'input   {args.input} ({n_records:,} records)')
print(f'output  {out_path}')
print(f'mode    {args.mode}' + (f' · {args.model} @ {args.litellm_host}' if use_llm else ''))
print(f'workers {args.workers} · batch {args.batch_size}', flush=True)

writer = None
tally = Tally()
bar = tqdm(total=n_records, unit='rec', dynamic_ncols=True, disable=args.tqdm_off)
run_start = time.perf_counter()

try:
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for batch in iter_batches(args.input, args.text_column, args.id_column, args.keep_columns, args.encoding, args.batch_size):
            rows = list(pool.map(process, batch['text'].to_pylist()))
            tally.add_rows(rows)
            table = to_table(rows, batch, args.mode, args.model if use_llm else None, args.keep_columns, args.masked_only)
            if writer is None:
                writer = pq.ParquetWriter(out_path, table.schema)
            writer.write_table(table)

            bar.set_postfix(errors=tally.errors.total(), unmatched=tally.unmatched)
            if args.tqdm_off:
                print(tally.progress(n_records), flush=True)
finally:
    bar.close()
    # Close even on interrupt so the parquet footer is written
    if writer is not None:
        writer.close()

elapsed = time.perf_counter() - run_start
print(f'done: {tally.n:,} records in {timedelta(seconds=round(elapsed))} ({tally.n / elapsed:.2f} rec/s) -> {out_path if writer else "no output"}')
print(tally.summary())
