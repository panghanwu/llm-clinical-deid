# Template rules: regexes for labeled fields in clinical note templates (currently TSGH's)
#   PATTERNS keys must be categories in masks.toml; categories without patterns are left to the LLM
#   Each pattern masks its named groups starting with "v", or the whole match if none
#   Inline flags go first, e.g. (?i) or (?m)
#   Check with: python template.py [sample text ...]

import re
import sys
from typing import Iterable

from deid import CATEGORIES, Category, Span

# --- Shared fragments ---

H = r'[ \t　]*'  # horizontal only, so an empty field never captures the next line
SEP = rf'{H}[:：]{H}'
SEP_OR_TAB = rf'(?:{SEP}|{H}\t{H})'
CJK = r'一-鿿'

# Unspaced fields (姓名：諸葛亮性別：男): a name ends at a non-CJK char or the next label
NEXT_LABEL = '性別|年齡|出生|生日|病歷|身分|電話|地址|科別|床號|醫師|主治|護理'
CJK_NAME = rf'[{CJK}]{{2,4}}(?=$|[^{CJK}]|{NEXT_LABEL})'
EN_WORD = r"[A-Za-z][A-Za-z'.\-]*"
EN_NAME = rf'{EN_WORD}(?:,?[ ](?!{EN_WORD}{H}[:：]){EN_WORD}){{0,3}}'  # up to 4 words, stops before "Label:"
NAME = rf'(?:{CJK_NAME}|{EN_NAME})'

CODE = r'[A-Za-z0-9]*[0-9][A-Za-z0-9]*'  # needs a digit, so prose after a label never matches
DATE_VALUE = (
    r'(?:\d{2,4}[/\-.]\d{1,2}[/\-.]\d{1,2}'
    rf'|(?:民國{H})?\d{{2,4}}{H}年{H}\d{{1,2}}{H}月{H}\d{{1,2}}{H}日'
    r'|\d{7,8}(?!\d))'
)

# --- Patterns ---

PATTERNS = {
    'NAME_PATIENT': [
        rf'(?:病患|病人)?姓{H}名{SEP_OR_TAB}(?P<v>{NAME})',
        rf'病患姓名{H}(?P<v>{CJK_NAME})(?={H}性{H}別)',  # colon omitted before the sex field
        rf'(?<![A-Za-z])(?<![A-Za-z] )(?:Patient{H})?Name{SEP}(?P<v>{NAME})',  # not "Drug Name:"
    ],
    'NAME_CLINICIAN': [
        # Colon or tab required: "主治醫師同意出院" is prose
        rf'(?:醫師(?:姓名)?|助手[一二三]?|檢查人員|技術員|醫檢師|護理師){SEP_OR_TAB}(?:\(DOC\d+\))?(?P<v>{NAME})',
        rf'(?i)\b(?:Doctor|SUPERVISOR|REPORTER|Operator){SEP}(?P<v>{NAME})',
        rf'(?i)Progress{H}Note{H}By{H}(?P<v>{NAME})',
        rf'病歷修訂評核{H}By{H}(?P<v>{NAME})',
        # Signature line: 司馬懿主治醫師(核專醫字第001234號)
        rf'(?m)^{H}(?P<v>[{CJK}]{{2,4}}?)(?:主治醫師|住院醫師|檢查醫師|報告醫師|醫檢師|醫師){H}[（(][^)）\n]*字第',
        # Report / certifying pair: 司馬懿醫師 / 周瑜醫師 (核專醫字第001234號)
        rf'(?<![{CJK}])(?P<v>[{CJK}]{{2,4}}?)醫師{H}/{H}(?P<v2>[{CJK}]{{2,4}}?)醫師{H}[（(][^)）\n]*字第',
    ],
    'CONTACT': [
        rf'(?:電{H}話|手{H}機){H}[:：]?{H}(?P<v>[0-9()\-]{{8,20}})(?![0-9()\-])',
        r'(?<!\d)09\d{2}-?\d{3}-?\d{3}(?!\d)',  # mobile
        r'[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}',  # email
    ],
    'DATE': [
        rf'(?:生日|出生日期|出生年月日){SEP}(?P<v>{DATE_VALUE})',
        rf'(?i)\bBirth{H}date(?:{SEP}|{H})(?P<v>{DATE_VALUE})',
        # Unlabeled dates need a year: "3/5" may be muscle power
        r'(?<![\d/.\-])(?:19|20)\d{2}(?P<sep>[-/.])(?:0?[1-9]|1[0-2])(?P=sep)(?:0?[1-9]|[12]\d|3[01])(?!\d)',
        r'(?<![\d/.\-])1[01]\d(?P<sep>[-/.])(?:0?[1-9]|1[0-2])(?P=sep)(?:0?[1-9]|[12]\d|3[01])(?!\d)',  # ROC 100-119
        rf'(?:民國{H})?(?<!\d)(?:\d{{2,3}}|(?:19|20)\d{{2}}){H}年{H}\d{{1,2}}{H}月(?:{H}\d{{1,2}}{H}日)?',
    ],
    'LOCATION': [
        rf'地{H}址{SEP}(?P<v>[^\s|，,；;]+)',
    ],
    'ID': [
        rf'病{H}歷{H}號(?:碼)?(?:{SEP}|{H})(?P<v>{CODE})',
        rf'(?:History|Hx){H}Number{SEP}(?P<v>{CODE})',
        rf'\bMRN(?:{SEP}|{H})(?P<v>{CODE})',
        rf'病理號(?:{SEP}|{H})(?P<v>{CODE})',
        r'(?<![A-Za-z0-9])[A-Z][0-9]{9}(?![0-9])',  # national ID and new-format resident certificate
        r'\((?P<v>DOC\d+)\)',  # staff code
        rf'(?:核|放射|放診|神|婦)(?:專醫|專)?(?P<v>字第{H}[0-9A-Za-z]+{H}號)',  # clinician license; keeps the issuer
    ],
}

# Field values meaning "empty"; masking them would hit every occurrence
STOP_VALUES = {'無', '不詳', '同上', '未知', '未提供', '待查', 'na', 'n/a', 'none', 'nil', 'unknown'}


# --- Engine (DO NOT EDIT BELOW) ---

def compile_rules(categories: list[Category], patterns: dict[str, list[str]]) -> list[tuple[str, re.Pattern]]:
    # Fail at import on template.py typos
    keys = [c.key for c in categories]
    if unknown := sorted(set(patterns) - set(keys)):
        raise ValueError(f'template.py: categories not in masks.toml: {unknown}')
    rules = []
    for key in keys:
        for p in patterns.get(key, []):
            try:
                rules.append((key, re.compile(p)))
            except re.error as e:
                raise ValueError(f'{key} pattern {p!r}: {e}') from e
    return rules

RULES = compile_rules(CATEGORIES, PATTERNS)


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


# Guarded: pipeline.py imports this module
if __name__ == '__main__':
    print(f'{len(RULES)} rules OK')
    for text in sys.argv[1:]:
        for s in prefilter(text):
            print(f'{s.category:<16}{s.text}')
