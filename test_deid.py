import pytest

from deid import Span, apply_rules, compile_rules, masked_ratio, prefilter, split_text
from masks import FRAGMENTS

# All names and numbers below are synthetic


def found(text: str) -> set[tuple[str, str]]:
    return {(s.text, s.category) for s in prefilter(text)}


@pytest.mark.parametrize('text, expected', [
    # Patient name
    ('姓名：王小明\n性別：男', {('王小明', 'NAME_PATIENT')}),
    ('姓 名：王小明 性別：男', {('王小明', 'NAME_PATIENT')}),
    ('病患姓名：王小明性別：男', {('王小明', 'NAME_PATIENT')}),
    ('病患姓名 王小明 性別 男', {('王小明', 'NAME_PATIENT')}),
    ('姓名\t王小明', {('王小明', 'NAME_PATIENT')}),
    ('Patient Name: WANG XIAO MING Sex: M', {('WANG XIAO MING', 'NAME_PATIENT')}),
    # Identifiers
    ('病歷號：12345678', {('12345678', 'ID')}),
    ('病歷號碼 A1234567 科別：內科', {('A1234567', 'ID')}),
    ('MRN 12345678', {('12345678', 'ID')}),
    ('病理號：S1234567', {('S1234567', 'ID')}),
    ('身分證：A123456789', {('A123456789', 'ID')}),
    ('ID A223456789 checked', {('A223456789', 'ID')}),
    # Clinicians
    ('主治醫師：陳大文(DOC12345)', {('陳大文', 'NAME_CLINICIAN'), ('DOC12345', 'ID')}),
    ('主治醫師：(DOC12345)陳大文', {('陳大文', 'NAME_CLINICIAN'), ('DOC12345', 'ID')}),
    ('主治醫師：陳大文醫師', {('陳大文', 'NAME_CLINICIAN')}),
    ('助手一：林小華', {('林小華', 'NAME_CLINICIAN')}),
    ('SUPERVISOR: Chen Da Wen', {('Chen Da Wen', 'NAME_CLINICIAN')}),
    ('Progress Note By 陳大文 醫師, at 2024-03-05', {('陳大文', 'NAME_CLINICIAN'), ('2024-03-05', 'DATE')}),
    ('主治醫師病歷修訂評核 By 陳大文 主治醫師', {('陳大文', 'NAME_CLINICIAN')}),
    ('陳大文主治醫師(核專醫字第001234號)', {('陳大文', 'NAME_CLINICIAN'), ('字第001234號', 'ID')}),
    ('陳大文醫師 / 林小華醫師 (核專醫字第001234號)', {('陳大文', 'NAME_CLINICIAN'), ('林小華', 'NAME_CLINICIAN'), ('字第001234號', 'ID')}),
    # Dates
    ('生日：79/03/05', {('79/03/05', 'DATE')}),
    ('出生日期：19900305', {('19900305', 'DATE')}),
    ('生日：民國79年3月5日', {('民國79年3月5日', 'DATE')}),
    ('Birth date 1990/03/05', {('1990/03/05', 'DATE')}),
    ('113/03/05 入院', {('113/03/05', 'DATE')}),
    ('113年3月5日入院', {('113年3月5日', 'DATE')}),
    # Contact and location
    ('電話：(02)2345-6789', {('(02)2345-6789', 'CONTACT')}),
    ('家屬手機0912-345-678', {('0912-345-678', 'CONTACT')}),
    ('聯絡 xiaoming.wang@example.com', {('xiaoming.wang@example.com', 'CONTACT')}),
    ('地址：台北市內湖區成功路二段1號', {('台北市內湖區成功路二段1號', 'LOCATION')}),
])
def test_detects(text, expected):
    assert found(text) == expected


@pytest.mark.parametrize('text', [
    '肌力 3/5，GCS E4V5M6',
    'BP 120/80 mmHg, HR 80',
    'CXR: pneumonia vs. atelectasis\nFollow up at OPD',
    '主治醫師同意出院，請醫師評估 再決定',
    'Drug Name: Aspirin',
    '姓名：\n性別：男',
    '姓名：不詳',
    '病歷號：無',
    '病史20年3個月',
    'Lot A1234567890',
])
def test_ignores(text):
    assert found(text) == set()


def test_staff_names():
    assert found('今日由陳大文查房') == set()
    assert {(s.text, s.category) for s in prefilter('今日由陳大文查房', staff_names=['陳大文'])} == {('陳大文', 'NAME_CLINICIAN')}


@pytest.mark.parametrize('category', [
    {'key': 'X', 'placeholder': '[X]', 'description': 'x', 'patterns': [r'${NO_SUCH_FRAGMENT}']},
    {'key': 'X', 'placeholder': '[X]', 'description': 'x', 'patterns': [r'(unclosed']},
    {'key': 'X', 'placeholder': '[X]', 'description': 'x', 'patern': []},
    {'key': 'X', 'placeholder': '[X]', 'description': 'x', 'action': 'age_cap'},
])
def test_compile_rejects_typos(category):
    with pytest.raises(ValueError):
        compile_rules([category], FRAGMENTS)


@pytest.mark.parametrize('text, spans, expected', [
    ('無特殊發現', [], 0.0),
    ('王小明', [Span('王小明', 'NAME_PATIENT')], 1.0),
    ('姓名：王小明，2024-03-05 入院', [Span('王小明', 'NAME_PATIENT'), Span('2024-03-05', 'DATE')], 0.65),  # 13 of 20 chars
    ('85歲男性', [Span('85歲', 'AGE')], 0.0),  # kept by age_cap
    ('', [], 0.0),
])
def test_masked_ratio(text, spans, expected):
    assert masked_ratio(text, apply_rules(text, spans)) == expected


def test_split_text_short():
    assert split_text('短文', max_chars=100) == ['短文']


def test_split_text_long():
    text = 'a' * 95 + '王小明' + 'b' * 300
    segments = split_text(text, max_chars=100, overlap=10)
    assert all(len(s) <= 100 for s in segments)
    assert any('王小明' in s for s in segments)  # cut at 100 but caught by the overlap
    assert segments[-1].endswith('b')


def test_split_text_rejects_overlap_too_large():
    # Would never advance; used to loop forever
    with pytest.raises(ValueError):
        split_text('a' * 1000, max_chars=300, overlap=200)


def test_split_text_prefers_line_breaks():
    text = 'x' * 70 + '\n' + 'y' * 70
    assert split_text(text, max_chars=100, overlap=10)[0] == 'x' * 70 + '\n'
