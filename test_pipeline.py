import pyarrow as pa
import pytest

from deid import Span
from pipeline import Tally, finish, merge_segments, prepare
from run_vllm import harmony_final, rechunk

# All names and numbers below are synthetic; no test calls an LLM

NOTE = '姓名：王小明\n家屬陳美玲陪同'
PATIENT = Span('王小明', 'NAME_PATIENT')
RELATIVE = Span('陳美玲', 'NAME_OTHER')


def test_prepare_premask_masks_before_llm():
    p = prepare(NOTE, 'premask', max_chars=8000)
    assert p.template_spans == [PATIENT]
    assert p.segments == ['姓名：[NAME_PATIENT]\n家屬陳美玲陪同']


@pytest.mark.parametrize('mode, template_spans', [('union', [PATIENT]), ('llm', None)])
def test_prepare_raw_modes(mode, template_spans):
    p = prepare(NOTE, mode, max_chars=8000)
    assert p.template_spans == template_spans
    assert p.segments == [NOTE]


def test_prepare_template_and_empty_have_no_llm_input():
    assert prepare(NOTE, 'template', max_chars=8000).segments == []
    p = prepare('', 'premask', max_chars=8000)
    assert p.segments == [] and p.template_spans is None


def test_prepare_splits_long_text():
    p = prepare('a' * 1200, 'llm', max_chars=500)
    assert len(p.segments) > 1


@pytest.mark.parametrize('mode', ['premask', 'union', 'llm'])
def test_finish_masks_llm_spans(mode):
    row = finish(prepare(NOTE, mode, 8000), mode, [[RELATIVE]])
    assert row['masked_text'] == '姓名：[NAME_PATIENT]\n家屬[NAME_OTHER]陪同' if mode != 'llm' else '姓名：王小明\n家屬[NAME_OTHER]陪同'
    assert row['error'] is None and row['unmatched_spans'] == []


def test_finish_reports_unmatched():
    row = finish(prepare(NOTE, 'llm', 8000), 'llm', [[Span('陳 美玲', 'NAME_OTHER')]])
    assert row['unmatched_spans'] == [{'text': '陳 美玲', 'category': 'NAME_OTHER'}]


def test_finish_error_leaves_text_unset():
    row = finish(prepare(NOTE, 'premask', 8000), 'premask', None, 'TruncatedOutput: reached max_tokens')
    assert row['masked_text'] is None and row['masked_ratio'] is None and row['template_spans'] is None
    assert row['error'].startswith('TruncatedOutput')


def test_finish_empty_text():
    row = finish(prepare('', 'premask', 8000), 'premask')
    assert row['masked_text'] == '' and row['masked_ratio'] == 0.0 and row['error'] is None


def test_merge_segments_first_category_wins():
    merged = merge_segments([[Span('王小明', 'NAME_PATIENT')], [Span('王小明', 'NAME_OTHER'), RELATIVE]])
    assert merged == [PATIENT, RELATIVE]


def test_tally():
    a, b = Tally(), Tally()
    a.add_rows([{'unmatched_spans': [{}], 'error': None}, {'unmatched_spans': None, 'error': 'ValidationError: x'}])
    b.add_rows([{'unmatched_spans': [], 'error': 'TruncatedOutput: y'}])
    a.add(b)
    assert (a.n, a.unmatched, dict(a.errors)) == (3, 1, {'ValidationError': 1, 'TruncatedOutput': 1})
    assert a.progress(10, done_before=5) == 'processed 8/10 (errors 2, unmatched 1)'


def test_rechunk_ignores_input_batch_sizes():
    batches = [pa.table({'x': list(range(i, i + n))}) for i, n in [(0, 3), (3, 5), (8, 1), (9, 4)]]
    chunks = list(rechunk(iter(batches), 4))
    assert [c.num_rows for c in chunks] == [4, 4, 4, 1]
    assert [v for c in chunks for v in c['x'].to_pylist()] == list(range(13))


@pytest.mark.parametrize('output', [
    '<|channel|>analysis<|message|>Find names.<|end|><|start|>assistant<|channel|>final <|constrain|>json<|message|>{"spans": []}<|return|>',
    '<|channel|>final json<|message|>{"spans": []}<|end|>',
    '<|channel|>final<|message|>{"spans": []}',
])
def test_harmony_final(output):
    assert harmony_final(output) == '{"spans": []}'
