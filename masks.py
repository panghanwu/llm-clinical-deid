# De-identification reference, aligned with HIPAA Safe Harbor (45 CFR 164.514(b)(2))
# Extraction (key/description/patterns) is decoupled from handling (action), see deid.py.
#
# Actions:
#   mask     replace with placeholder (default)
#   age_cap  keep ages below `cap` verbatim, replace the rest with placeholder
#
# Patterns (institutional template prefilter):
#   Each pattern masks its named groups starting with "v", or the whole match if it has none.
#   ${NAME} inserts a shared fragment defined at the bottom of this file; write a literal $ as $$.
#   Flags go inline at the start, e.g. (?i) or (?m).

CATEGORIES = [
    # HIPAA #1 (patient)
    {
        'key': 'NAME_PATIENT',
        'placeholder': '[NAME_PATIENT]',
        'description': "Patient's personal name",
        'action': 'mask',
        'patterns': [
            r'(?:病患|病人)?姓${H}名${SEP_OR_TAB}(?P<v>${NAME})',
            r'病患姓名${H}(?P<v>${CJK_NAME})(?=${H}性${H}別)',  # colon omitted before the sex field
            r'(?<![A-Za-z])(?<![A-Za-z] )(?:Patient${H})?Name${SEP}(?P<v>${NAME})',  # not "Drug Name:"
        ],
    },

    # Not required by HIPAA; masked per internal policy
    {
        'key': 'NAME_CLINICIAN',
        'placeholder': '[NAME_CLINICIAN]',
        'description': 'Any clinical staff name (attending physician, performing physician, assistant, resident, nurse, etc.)',
        'action': 'mask',
        'patterns': [
            # A colon or tab is required, since "主治醫師同意出院" is prose
            r'(?:醫師(?:姓名)?|助手[一二三]?|檢查人員|技術員|醫檢師|護理師)${SEP_OR_TAB}(?:\(DOC\d+\))?(?P<v>${NAME})',
            r'(?i)\b(?:Doctor|SUPERVISOR|REPORTER|Operator)${SEP}(?P<v>${NAME})',
            r'(?i)Progress${H}Note${H}By${H}(?P<v>${NAME})',
            r'病歷修訂評核${H}By${H}(?P<v>${NAME})',
            # Signature line: 王小明主治醫師(核專醫字第001234號)
            r'(?m)^${H}(?P<v>[${CJK}]{2,4}?)(?:主治醫師|住院醫師|檢查醫師|報告醫師|醫檢師|醫師)${H}[（(][^)）\n]*字第',
            # Report / certifying pair: 王小明醫師 / 陳大文醫師 (核專醫字第001234號)
            r'(?<![${CJK}])(?P<v>[${CJK}]{2,4}?)醫師${H}/${H}(?P<v2>[${CJK}]{2,4}?)醫師${H}[（(][^)）\n]*字第',
        ],
    },

    # HIPAA #1 (relatives, household members, employers)
    {
        'key': 'NAME_OTHER',
        'placeholder': '[NAME_OTHER]',
        'description': 'Any other personal name (relative, household member, caregiver, third party), or the name of the employer or workplace of the patient, relatives, or household members (company, school, organization); generic job or industry descriptions are not included',
        'action': 'mask',
        'patterns': [],  # no fixed field; left to the LLM
    },

    # HIPAA #4, #5, #6, #14, #15
    {
        'key': 'CONTACT',
        'placeholder': '[CONTACT]',
        'description': 'Any contact or online information (phone, fax, email, URL, IP address, social media account) — not distinguished by type',
        'action': 'mask',
        'patterns': [
            r'(?:電${H}話|手${H}機)${H}[:：]?${H}(?P<v>[0-9()\-]{8,20})(?![0-9()\-])',
            r'(?<!\d)09\d{2}-?\d{3}-?\d{3}(?!\d)',  # mobile
            r'[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}',  # email
        ],
    },

    # HIPAA #3 (dates); Safe Harbor removes all date elements except year
    {
        'key': 'DATE',
        'placeholder': '[DATE]',
        'description': 'Any date element more specific than year related to the patient (birth, admission, discharge, visit, exam, procedure, death, etc.), including year-month, month-day, or month-only expressions; year-only values are not included',
        'action': 'mask',
        'patterns': [
            r'(?:生日|出生日期|出生年月日)${SEP}(?P<v>${DATE_VALUE})',
            r'(?i)\bBirth${H}date(?:${SEP}|${H})(?P<v>${DATE_VALUE})',
            # Unlabeled dates must include a year; "3/5" may be muscle power or a ratio
            r'(?<![\d/.\-])(?:19|20)\d{2}(?P<sep>[-/.])(?:0?[1-9]|1[0-2])(?P=sep)(?:0?[1-9]|[12]\d|3[01])(?!\d)',
            r'(?<![\d/.\-])1[01]\d(?P<sep>[-/.])(?:0?[1-9]|1[0-2])(?P=sep)(?:0?[1-9]|[12]\d|3[01])(?!\d)',  # ROC 100-119
            r'(?:民國${H})?(?<!\d)(?:\d{2,3}|(?:19|20)\d{2})${H}年${H}\d{1,2}${H}月(?:${H}\d{1,2}${H}日)?',
        ],
    },

    # HIPAA #3 (ages over 89)
    {
        'key': 'AGE',
        'placeholder': '[AGE_90+]',
        'description': 'Age of any person mentioned in the notes',
        'action': 'age_cap',
        'cap': 90,
        'patterns': [],  # left to the LLM
    },

    # HIPAA #2; all subdivisions smaller than a state, city and county included (Taiwan has no state level)
    {
        'key': 'LOCATION',
        'placeholder': '[LOCATION]',
        'description': 'Geographic subdivision smaller than country (address, street, district, city, county, zip code)',
        'action': 'mask',
        'patterns': [
            r'地${H}址${SEP}(?P<v>[^\s|，,；;]+)',
        ],
    },

    # HIPAA #7–#13, #18
    {
        'key': 'ID',
        'placeholder': '[ID]',
        'description': 'Any identifying number or code (national ID, resident certificate, MRN, NHI card number, health plan ID, account number, certificate/license number, vehicle license plate, vehicle or device serial, etc.)',
        'action': 'mask',
        'patterns': [
            r'病${H}歷${H}號(?:碼)?(?:${SEP}|${H})(?P<v>${CODE})',
            r'(?:History|Hx)${H}Number${SEP}(?P<v>${CODE})',
            r'\bMRN(?:${SEP}|${H})(?P<v>${CODE})',
            r'病理號(?:${SEP}|${H})(?P<v>${CODE})',
            r'(?<![A-Za-z0-9])[A-Z][0-9]{9}(?![0-9])',  # national ID and new-format resident certificate
            r'\((?P<v>DOC\d+)\)',  # staff code
            r'(?:核|放射|放診|神|婦)(?:專醫|專)?(?P<v>字第${H}[0-9A-Za-z]+${H}號)',  # clinician license; keeps the issuer
        ],
    },
]

# Field values that mean "empty"; masking them would replace the word everywhere in the note
STOP_VALUES = {'無', '不詳', '同上', '未知', '未提供', '待查', 'na', 'n/a', 'none', 'nil', 'unknown'}


# --- Shared fragments ---

H = r'[ \t　]*'  # horizontal whitespace only, so an empty field never captures the next line
SEP = rf'{H}[:：]{H}'
SEP_OR_TAB = rf'(?:{SEP}|{H}\t{H})'
CJK = r'一-鿿'

# Fields are often unspaced (姓名：王小明性別：男), so a name must end at a non-CJK char or the next label
NEXT_LABEL = '性別|年齡|出生|生日|病歷|身分|電話|地址|科別|床號|醫師|主治|護理'
CJK_NAME = rf'[{CJK}]{{2,4}}(?=$|[^{CJK}]|{NEXT_LABEL})'
EN_WORD = r"[A-Za-z][A-Za-z'.\-]*"
EN_NAME = rf'{EN_WORD}(?:,?[ ](?!{EN_WORD}{H}[:：]){EN_WORD}){{0,3}}'  # up to 4 words, stops before "Label:"
NAME = rf'(?:{CJK_NAME}|{EN_NAME})'

CODE = r'[A-Za-z0-9]*[0-9][A-Za-z0-9]*'  # at least one digit, so a label followed by prose never matches
DATE_VALUE = (
    r'(?:\d{2,4}[/\-.]\d{1,2}[/\-.]\d{1,2}'
    rf'|(?:民國{H})?\d{{2,4}}{H}年{H}\d{{1,2}}{H}月{H}\d{{1,2}}{H}日'
    r'|\d{7,8}(?!\d))'
)

FRAGMENTS = {
    'H': H,
    'SEP': SEP,
    'SEP_OR_TAB': SEP_OR_TAB,
    'CJK': CJK,
    'CJK_NAME': CJK_NAME,
    'NAME': NAME,
    'CODE': CODE,
    'DATE_VALUE': DATE_VALUE,
}
