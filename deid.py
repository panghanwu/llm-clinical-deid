import re
import tomllib
from pathlib import Path
from typing import Literal, NamedTuple

from pydantic import BaseModel, model_validator

__version__ = '1.0.0'  # recorded in every output; see MAINTAINING.md


class Span(NamedTuple):
    text: str
    category: str


class Category(BaseModel, extra='forbid'):  # typos in masks.toml fail at import
    key: str
    placeholder: str
    description: str
    action: Literal['mask', 'age_cap'] = 'mask'
    cap: int | None = None

    @model_validator(mode='after')
    def check_cap(self):
        if self.action == 'age_cap' and self.cap is None:
            raise ValueError(f'{self.key}: age_cap needs cap')
        return self


def load_categories(path: Path) -> list[Category]:
    with open(path, 'rb') as f:
        return [Category.model_validate(c) for c in tomllib.load(f)['category']]

CATEGORIES = load_categories(Path(__file__).parent / 'masks.toml')
BY_KEY = {c.key: c for c in CATEGORIES}
PLACEHOLDERS = [c.placeholder for c in CATEGORIES]
PLACEHOLDER_PATTERN = re.compile('|'.join(re.escape(p) for p in PLACEHOLDERS))


def parse_age(text: str) -> int | None:
    m = re.search(r'\d+', text)
    return int(m.group()) if m else None

def cook_replacement(span: Span, category: Category) -> str:
    if category.action == 'age_cap':
        age = parse_age(span.text)
        if age is not None and age < category.cap:
            return span.text
    return category.placeholder  # unparseable ages included

def span_pattern(text: str) -> str:
    # Any whitespace between characters; LLMs often alter it when copying
    return r'\s*'.join(re.escape(c) for c in text if not c.isspace())

def apply_rules(text: str, spans: list[Span]) -> str:
    # Skip spans containing a placeholder (LLM echoing premasked text)
    spans = [s for s in spans if s.text.strip() and not any(p in s.text for p in PLACEHOLDERS)]
    replacements = {s.text: cook_replacement(s, BY_KEY[s.category]) for s in spans}
    replacements = {k: v for k, v in replacements.items() if k != v}
    if not replacements:
        return text

    # Single pass, longest first: overlaps and placeholders are never re-matched
    keys = sorted(replacements, key=lambda k: len(re.sub(r'\s+', '', k)), reverse=True)
    pattern = re.compile('|'.join(f'({span_pattern(k)})' for k in keys))
    return pattern.sub(lambda m: replacements[keys[m.lastindex - 1]], text)

def split_text(text: str, max_chars: int, overlap: int = 200) -> list[str]:
    # Segments of at most max_chars, cut at a line break if possible; overlap keeps boundary values whole
    if len(text) > max_chars and max_chars // 2 <= overlap:
        # Otherwise segments may never advance
        raise ValueError(f'max_chars ({max_chars}) must be more than twice the overlap ({overlap})')
    segments, start = [], 0
    while len(text) - start > max_chars:
        end = start + max_chars
        cut = text.rfind('\n', start + max_chars // 2, end)
        end = cut + 1 if cut != -1 else end
        segments.append(text[start:end])
        start = end - overlap
    return segments + [text[start:]]

def masked_ratio(source: str, masked: str) -> float:
    # Share of source characters masked (0-1); kept ages count as unmasked
    if not source:
        return 0.0
    return round(1 - len(PLACEHOLDER_PATTERN.sub('', masked)) / len(source), 4)
