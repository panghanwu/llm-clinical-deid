import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Literal

import pyarrow as pa

from deid import Span, apply_rules, masked_ratio, prefilter, span_pattern, split_text
from hashing import hash_text

# Shared by run.py (LiteLLM) and run_vllm.py (in-process vLLM): everything except how the LLM is called

Mode = Literal['premask', 'union', 'template', 'llm']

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
    ('elapsed_s', pa.float64()),  # null in run_vllm.py, which processes whole chunks at once
    ('error', pa.string()),  # null on success
])
MASKED_ONLY_SCHEMA = pa.schema([FULL_SCHEMA.field('source_sha256'), FULL_SCHEMA.field('masked_text')])


def describe_error(e: Exception) -> str:
    return f'{type(e).__name__}: {e}'


@dataclass
class Prepared:
    text: str
    sha256: str
    base: str = ''  # what the LLM reads: template-masked text for premask, raw text otherwise
    template_spans: list[Span] | None = None
    segments: list[str] = field(default_factory=list)  # LLM inputs; empty when there is nothing for the LLM to read
    error: str | None = None


def prepare(text: str, mode: Mode, max_chars: int) -> Prepared:
    p = Prepared(text, hash_text(text))
    if not text:
        return p
    try:
        p.template_spans = prefilter(text) if mode != 'llm' else None
        p.base = apply_rules(text, p.template_spans) if mode == 'premask' else text
        p.segments = split_text(p.base, max_chars) if mode != 'template' else []
    except Exception as e:
        p.error, p.segments = describe_error(e), []
    return p


def merge_segments(segment_spans: list[list[Span]]) -> list[Span]:
    # The first category found for a span text wins, across and within segments
    spans = {}
    for segment in segment_spans:
        for s in segment:
            spans.setdefault(s.text, s)
    return list(spans.values())


def finish(p: Prepared, mode: Mode, segment_spans: list[list[Span]] | None = None, error: str | None = None) -> dict:
    # segment_spans: LLM spans for each of p.segments; None in template mode or when the LLM call failed (with error)
    row = {
        'source_sha256': p.sha256, 'masked_text': None, 'masked_ratio': None,
        'template_spans': None, 'llm_spans': None, 'unmatched_spans': None, 'error': p.error or error,
    }
    if row['error'] is None:
        if not p.text:
            row['masked_text'] = ''
        else:
            try:
                llm_spans = merge_segments(segment_spans) if mode != 'template' else None
                to_apply = llm_spans if mode == 'premask' else (p.template_spans or []) + (llm_spans or [])
                row.update(
                    masked_text=apply_rules(p.base, to_apply),
                    template_spans=None if p.template_spans is None else [s._asdict() for s in p.template_spans],
                    llm_spans=None if llm_spans is None else [s._asdict() for s in llm_spans],
                    unmatched_spans=None if llm_spans is None else [s._asdict() for s in llm_spans if not re.search(span_pattern(s.text), p.base)],
                )
            except Exception as e:
                row['error'] = describe_error(e)
    if row['masked_text'] is not None:
        row['masked_ratio'] = masked_ratio(p.text, row['masked_text'])
    return row


def to_table(rows: list[dict], batch: pa.Table, mode: str, model: str | None, keep_columns: tuple[str, ...], masked_only: bool) -> pa.Table:
    # batch is the iter_batches table the rows came from, in the same order
    for row, rid in zip(rows, batch['record_id'].to_pylist()):
        row.update(record_id=rid, mode=mode, model=model)
    if masked_only:
        return pa.Table.from_pylist(rows, schema=MASKED_ONLY_SCHEMA)
    table = pa.Table.from_pylist(rows, schema=FULL_SCHEMA)
    for c in keep_columns:
        table = table.append_column(c, batch[f'keep:{c}'])
    return table


@dataclass
class Tally:
    n: int = 0
    unmatched: int = 0
    errors: Counter = field(default_factory=Counter)  # exception type -> count

    def add_rows(self, rows: list[dict]) -> None:
        self.n += len(rows)
        self.unmatched += sum(bool(r['unmatched_spans']) for r in rows)
        self.errors.update(r['error'].split(':', 1)[0] for r in rows if r['error'] is not None)

    def add(self, other: 'Tally') -> None:
        self.n += other.n
        self.unmatched += other.unmatched
        self.errors.update(other.errors)

    def progress(self, total: int, done_before: int = 0) -> str:
        # done_before: records finished by earlier runs (run_vllm.py resume); errors and unmatched count this run only
        return f'processed {done_before + self.n:,}/{total:,} (errors {self.errors.total()}, unmatched {self.unmatched})'

    def summary(self) -> str:
        types = ', '.join(f'{k} {v}' for k, v in self.errors.most_common())
        return f'errors: {self.errors.total()}' + (f' ({types})' if self.errors else '') + f' · unmatched: {self.unmatched}'
