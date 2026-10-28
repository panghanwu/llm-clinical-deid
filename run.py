import os
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Literal

import pyarrow as pa
import pyarrow.parquet as pq
import tyro

from deid import apply_rules, prefilter
from hashing import hash_text
from llm import extract_spans
from prompt import cook_pii_model, cook_system_prompt, load_schema
from records import iter_batches


@dataclass
class Args:
    input: Path
    """Input .txt file, directory of .txt files, .csv, or .parquet."""
    output: Path
    """Output directory; each run writes a new part-*.parquet."""
    mode: Literal['premask', 'union', 'template', 'llm'] = 'premask'
    """premask: template masks first, LLM reads masked text; union: both read raw text, spans merged; template / llm: single stage only."""
    schema: Path = Path('schema.yaml')
    text_column: str = 'text'
    id_column: str | None = None
    """Column used as record_id; row index if not given."""
    keep_columns: tuple[str, ...] = ()
    """Extra input columns copied to output (ignored with --masked-only)."""
    encoding: str = 'utf-8'
    """Input text encoding (e.g. cp950 for CSV)."""
    model: str = 'gpt-oss-120b'
    """model_name in the LiteLLM proxy config."""
    api_base: str = 'http://127.0.0.1:4000'
    """LiteLLM proxy URL."""
    api_key_env: str | None = 'LITELLM_MASTER_KEY'
    """Environment variable holding the API key, e.g. after `set -a; source ~/peter/.env; set +a`."""
    reasoning_effort: Literal['low', 'medium', 'high'] | None = 'low'
    timeout: float = 300
    """Seconds per LLM request attempt (the client retries twice); records still timing out get an error and are retried on resume."""
    workers: int = 8
    """Concurrent LLM requests."""
    batch_size: int = 64
    """Records per batch (also parquet row group)."""
    masked_only: bool = False
    """Output only source_sha256 and masked_text."""
    resume: bool = True
    """Skip records whose source_sha256 already has masked_text in the output directory."""


SPANS = pa.list_(pa.struct([('text', pa.string()), ('category', pa.string())]))
FULL_SCHEMA = pa.schema([
    ('source_sha256', pa.string()),
    ('masked_text', pa.string()),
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
schema = load_schema(args.schema)
use_llm = args.mode != 'template'
api_key = os.environ.get(args.api_key_env) if args.api_key_env else None
if use_llm and args.api_key_env and not api_key:
    raise SystemExit(f'{args.api_key_env} is not set')

extract = partial(
    extract_spans,
    sys_prompt=cook_system_prompt(schema),
    output_model=cook_pii_model(schema),
    model=f'litellm_proxy/{args.model}',  # SDK prefix for the proxy; the proxy routes by model_name
    api_base=args.api_base,
    api_key=api_key,
    reasoning_effort=args.reasoning_effort,
    timeout=args.timeout,
)


def process(text: str) -> dict:
    start = time.perf_counter()
    row = {'masked_text': None, 'template_spans': None, 'llm_spans': None, 'unmatched_spans': None, 'error': None}
    if not text:
        row['masked_text'] = ''
    else:
        try:
            template_spans = prefilter(text) if args.mode != 'llm' else None
            base = apply_rules(text, template_spans, schema) if args.mode == 'premask' else text
            llm_spans = extract(base) if use_llm else None
            to_apply = llm_spans if args.mode == 'premask' else (template_spans or []) + (llm_spans or [])
            row.update(
                masked_text=apply_rules(base, to_apply, schema),
                template_spans=None if template_spans is None else [s._asdict() for s in template_spans],
                llm_spans=None if llm_spans is None else [s._asdict() for s in llm_spans],
                unmatched_spans=None if llm_spans is None else [s._asdict() for s in llm_spans if s.text not in base],
            )
        except Exception as e:
            row['error'] = f'{type(e).__name__}: {e}'
    row['elapsed_s'] = time.perf_counter() - start
    return row


# Resume: a record is done once it has masked_text (errors leave it null)
args.output.mkdir(parents=True, exist_ok=True)
done = set()
if args.resume:
    for part in args.output.glob('*.parquet'):
        t = pq.read_table(part, columns=['source_sha256', 'masked_text'])
        done.update(h for h, m in zip(t['source_sha256'].to_pylist(), t['masked_text'].to_pylist()) if m is not None)

out_path = args.output / f'part-{time.strftime("%Y%m%d-%H%M%S")}.parquet'
writer = None
n_total = n_skipped = n_error = n_unmatched = 0

try:
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for batch in iter_batches(args.input, args.text_column, args.id_column, args.keep_columns, args.encoding, args.batch_size):
            hashes = [hash_text(t) for t in batch['text'].to_pylist()]
            todo = [i for i, h in enumerate(hashes) if h not in done]
            n_skipped += batch.num_rows - len(todo)
            if not todo:
                continue
            batch = batch.take(todo)
            hashes = [hashes[i] for i in todo]

            rows = list(pool.map(process, batch['text'].to_pylist()))
            for row, h, rid in zip(rows, hashes, batch['record_id'].to_pylist()):
                row.update(source_sha256=h, record_id=rid, mode=args.mode, model=args.model if use_llm else None)

            if args.masked_only:
                table = pa.Table.from_pylist(rows, schema=MASKED_ONLY_SCHEMA)
            else:
                table = pa.Table.from_pylist(rows, schema=FULL_SCHEMA)
                for c in args.keep_columns:
                    table = table.append_column(c, batch[c])

            if writer is None:
                writer = pq.ParquetWriter(out_path, table.schema)
            writer.write_table(table)

            n_total += len(rows)
            n_error += sum(r['error'] is not None for r in rows)
            n_unmatched += sum(bool(r['unmatched_spans']) for r in rows)
            print(f'processed {n_total} (errors {n_error}, unmatched {n_unmatched}, skipped {n_skipped})', flush=True)
finally:
    # Close even on interrupt so the parquet footer is written
    if writer is not None:
        writer.close()

print(f'done: {n_total} processed, {n_error} errors, {n_unmatched} with unmatched spans, {n_skipped} skipped -> {out_path if writer else "no output"}')
