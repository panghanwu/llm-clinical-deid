import re
from string import Template
from typing import Iterable, NamedTuple

from masks import CATEGORIES, FRAGMENTS, STOP_VALUES


class Span(NamedTuple):
    text: str
    category: str


FIELDS = {'key', 'placeholder', 'description', 'action', 'cap', 'patterns'}

def compile_rules(categories: list[dict], fragments: dict) -> list[tuple[str, re.Pattern]]:
    # Fail at import on masks.py typos
    rules = []
    for c in categories:
        if unknown := set(c) - FIELDS:
            raise ValueError(f'{c.get("key")}: unknown fields {sorted(unknown)}')
        if missing := {'key', 'placeholder', 'description'} - set(c):
            raise ValueError(f'{c.get("key")}: missing fields {sorted(missing)}')
        if c.get('action', 'mask') not in ('mask', 'age_cap') or (c.get('action') == 'age_cap' and 'cap' not in c):
            raise ValueError(f'{c["key"]}: invalid action/cap')
        for p in c.get('patterns', []):
            try:
                rules.append((c['key'], re.compile(Template(p).substitute(fragments))))
            except (KeyError, ValueError, re.error) as e:
                raise ValueError(f'{c["key"]} pattern {p!r}: {type(e).__name__}: {e}') from e
    return rules

RULES = compile_rules(CATEGORIES, FRAGMENTS)
BY_KEY = {c['key']: c for c in CATEGORIES}
PLACEHOLDERS = [c['placeholder'] for c in CATEGORIES]
PLACEHOLDER_PATTERN = re.compile('|'.join(re.escape(p) for p in PLACEHOLDERS))


def prefilter(text: str, staff_names: Iterable[str] = ()) -> list[Span]:
    spans = {}
    for category, pattern in RULES:
        keys = [k for k in pattern.groupindex if k.startswith('v')]
        for m in pattern.finditer(text):
            for value in ([m[k] for k in keys] if keys else [m.group()]):
                value = (value or '').strip()
                if len(value) >= 2 and value.lower() not in STOP_VALUES:
                    spans.setdefault(value, Span(value, category))

    # Staff roster hook; matching rules TBD
    for name in staff_names:
        if name in text:
            spans.setdefault(name, Span(name, 'NAME_CLINICIAN'))
    return list(spans.values())

def parse_age(text: str) -> int | None:
    m = re.search(r'\d+', text)
    return int(m.group()) if m else None

def cook_replacement(span: Span, rule: dict) -> str:
    action = rule.get('action', 'mask')
    if action == 'age_cap':
        age = parse_age(span.text)
        if age is not None and age < rule['cap']:
            return span.text
        return rule['placeholder']  # mask unparseable ages
    return rule['placeholder']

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
