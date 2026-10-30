import os
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import timedelta
from functools import partial
from pathlib import Path
from typing import Literal

import pyarrow as pa
import pyarrow.parquet as pq
import tyro
from dotenv import load_dotenv
from tqdm import tqdm

from deid import apply_rules, masked_ratio, prefilter, split_text
from hashing import hash_text
from llm import extract_spans
from prompt import cook_pii_model, cook_system_prompt
from records import count_records, iter_batches

# Project .env (LITELLM_HOST, LITELLM_API_KEY); variables already set in the shell take precedence
load_dotenv(Path(__file__).parent / '.env')


@dataclass
class Args:
    input: Path
    """Input .txt file, directory of .txt files, .csv, or .parquet."""
    output: Path = Path('runs')
    """Output directory; writes <input name>-deid.parquet, overwritten on each run."""
    mode: Literal['premask', 'union', 'template', 'llm'] = 'premask'
    """premask: template masks first, LLM reads masked text; union: both read raw text, spans merged; template / llm: single stage only."""
    text_column: str = 'text'
    id_column: str | None = None
    """Column used as record_id; row index if not given."""
    keep_columns: tuple[str, ...] = ()
    """Extra input columns copied to output (ignored with --masked-only)."""
    encoding: str = 'utf-8'
    """Input text encoding (e.g. cp950 for CSV)."""
    model: str = os.environ.get('MODEL_NAME', 'gpt-oss-120b')
    """model_name in the LiteLLM proxy config; defaults to MODEL_NAME from the project .env or the shell."""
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


SPANS = pa.list_(pa.struct([('text', pa.string()), ('category', pa.string())]))
FULL_SCHEMA = pa.schema([
    ('source_sha256', pa.string()),
    ('masked_text', pa.string()),
    ('masked_ratio', pa.float64()),  # share of source characters masked; outliers hint at broken output
    ('record_id', pa.string()),
    ('mode', pa.string()),
    ('model', pa.string()),
    ('template_spans', SPANS),
    ('llm_spans', SPANS),
    ('unmatched_spans', SPANS),  # LLM spans not found verbatim in its input, hence left unmasked
    ('elapsed_s', pa.float64()),
    ('error', pa.string()),  # null on success
])
MASKED_ONLY_SCHEMA = pa.schema([FULL_SCHEMA.field('source_sha256'), FULL_SCHEMA.field('masked_text')])


args = tyro.cli(Args)
use_llm = args.mode != 'template'
api_key = args.litellm_api_key or os.environ.get('LITELLM_API_KEY')
if use_llm and not api_key:
    raise SystemExit('LITELLM_API_KEY is not set; add it to the project .env or pass --litellm-api-key')

extract = partial(
    extract_spans,
    sys_prompt=cook_system_prompt(),
    output_model=cook_pii_model(),
    model=f'litellm_proxy/{args.model}',  # SDK prefix for the proxy; the proxy routes by model_name
    api_base=args.litellm_host,
    api_key=api_key,
    reasoning_effort=args.reasoning_effort,
    timeout=args.timeout,
)


def extract_segments(text: str) -> list:
    # Segments run one after another; the first category found for a span text wins
    spans = {}
    for segment in split_text(text, args.max_chars):
        for s in extract(segment):
            spans.setdefault(s.text, s)
    return list(spans.values())


def process(text: str) -> dict:
    start = time.perf_counter()
    h = hash_text(text)
    row = {'source_sha256': h, 'masked_text': None, 'masked_ratio': None, 'template_spans': None, 'llm_spans': None, 'unmatched_spans': None, 'error': None}
    if not text:
        row['masked_text'] = ''
    else:
        try:
            template_spans = prefilter(text) if args.mode != 'llm' else None
            base = apply_rules(text, template_spans) if args.mode == 'premask' else text
            llm_spans = extract_segments(base) if use_llm else None
            to_apply = llm_spans if args.mode == 'premask' else (template_spans or []) + (llm_spans or [])
            row.update(
                masked_text=apply_rules(base, to_apply),
                template_spans=None if template_spans is None else [s._asdict() for s in template_spans],
                llm_spans=None if llm_spans is None else [s._asdict() for s in llm_spans],
                unmatched_spans=None if llm_spans is None else [s._asdict() for s in llm_spans if s.text not in base],
            )
        except Exception as e:
            row['error'] = f'{type(e).__name__}: {e}'
            # Hash prefix and type only: record_id may be an MRN, and messages may echo model output with PII
            tqdm.write(f'error {h[:12]}: {type(e).__name__}')
    if row['masked_text'] is not None:
        row['masked_ratio'] = masked_ratio(text, row['masked_text'])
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
n_total = n_unmatched = 0
errors = Counter()  # exception type -> count
bar = tqdm(total=n_records, unit='rec', dynamic_ncols=True, disable=args.tqdm_off)
run_start = time.perf_counter()

try:
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for batch in iter_batches(args.input, args.text_column, args.id_column, args.keep_columns, args.encoding, args.batch_size):
            rows = list(pool.map(process, batch['text'].to_pylist()))
            for row, rid in zip(rows, batch['record_id'].to_pylist()):
                row.update(record_id=rid, mode=args.mode, model=args.model if use_llm else None)

            if args.masked_only:
                table = pa.Table.from_pylist(rows, schema=MASKED_ONLY_SCHEMA)
            else:
                table = pa.Table.from_pylist(rows, schema=FULL_SCHEMA)
                for c in args.keep_columns:
                    table = table.append_column(c, batch[f'keep:{c}'])

            if writer is None:
                writer = pq.ParquetWriter(out_path, table.schema)
            writer.write_table(table)

            n_total += len(rows)
            n_unmatched += sum(bool(r['unmatched_spans']) for r in rows)
            errors.update(r['error'].split(':', 1)[0] for r in rows if r['error'] is not None)
            bar.set_postfix(errors=errors.total(), unmatched=n_unmatched)
            if args.tqdm_off:
                print(f'processed {n_total:,}/{n_records:,} (errors {errors.total()}, unmatched {n_unmatched})', flush=True)
finally:
    bar.close()
    # Close even on interrupt so the parquet footer is written
    if writer is not None:
        writer.close()

elapsed = time.perf_counter() - run_start
print(f'done: {n_total:,} records in {timedelta(seconds=round(elapsed))} ({n_total / elapsed:.2f} rec/s) -> {out_path if writer else "no output"}')
error_types = ', '.join(f'{k} {v}' for k, v in errors.most_common())
print(f'errors: {errors.total()}' + (f' ({error_types})' if errors else '') + f' · unmatched: {n_unmatched}')
