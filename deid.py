import re
from typing import NamedTuple


class Span(NamedTuple):
    text: str
    category: str


def prefilter(text: str) -> list[Span]:
    # Institutional template rules; to be designed
    return []

def parse_age(text: str) -> int | None:
    m = re.search(r'\d+', text)
    return int(m.group()) if m else None

def cook_replacement(span: Span, rule: dict) -> str:
    action = rule.get('action', 'mask')
    if action == 'age_cap':
        age = parse_age(span.text)
        if age is not None and age < rule['cap']:
            return span.text
        return rule['placeholder']  # unparseable ages are masked conservatively
    return rule['placeholder']

def apply_rules(text: str, spans: list[Span], schema: list) -> str:
    rules = {c['key']: c for c in schema}
    placeholders = [c['placeholder'] for c in schema]

    # Skip spans that contain a placeholder, e.g. LLM echoing "[ID]" from premasked text
    spans = [s for s in spans if s.text and not any(p in s.text for p in placeholders)]
    replacements = {s.text: cook_replacement(s, rules[s.category]) for s in spans}
    replacements = {k: v for k, v in replacements.items() if k != v}
    if not replacements:
        return text

    # Single pass, longest first, so overlapping spans and replaced output are never re-matched
    pattern = re.compile('|'.join(re.escape(k) for k in sorted(replacements, key=len, reverse=True)))
    return pattern.sub(lambda m: replacements[m.group()], text)
