import queue
import threading
from types import SimpleNamespace

import pyarrow as pa
import pytest

from deid import Span
from pipeline import Tally, finish, merge_segments, prepare
from prompt import cook_pii_model
from run_vllm import Extractor, feed, harmony_final, rechunk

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


class FakeTokenizer:
    # One token per character of the rendered prompt
    def apply_chat_template(self, conversation, tokenize, add_generation_prompt, **kwargs):
        assert not tokenize
        return ''.join(m['content'] for m in conversation) + '<gen>'

    def encode(self, text, add_special_tokens):
        return list(text)


class FakeLLM:
    # Replies by note text; records which notes reached llm.chat
    def __init__(self, replies: dict[str, tuple[str, str]]):
        self.replies, self.seen = replies, []

    def chat(self, conversations, sampling, use_tqdm, chat_template_kwargs):
        outputs = []
        for c in conversations:
            note = c[-1]['content'].split('\n\n', 1)[1]
            self.seen.append(note)
            text, finish_reason = self.replies[note]
            outputs.append(SimpleNamespace(prompt_token_ids=[0] * 7, outputs=[SimpleNamespace(text=text, finish_reason=finish_reason, token_ids=[0] * 3)]))
        return outputs


def fake_extractor(replies: dict[str, tuple[str, str]]) -> Extractor:
    ex = Extractor.__new__(Extractor)  # skips loading a model
    ex.output_model, ex.sys_prompt, ex.template_kwargs = cook_pii_model(), 'sys', {}
    ex.tokenizer, ex.llm, ex.harmony, ex.reasoner = FakeTokenizer(), FakeLLM(replies), False, None
    ex.sampling = SimpleNamespace(max_tokens=3)
    return ex


def test_extractor_screens_long_prompts():
    ok = '{"spans": [{"text": "王小明", "category": "NAME_PATIENT"}]}'
    ex = fake_extractor({'x' * 9: (ok, 'stop'), 'cut': ('{"spans": [', 'length'), 'bad': ('{"spans": 1}', 'stop')})
    ex.max_model_len = ex.prompt_tokens('x' * 10)  # 10 x's leave no room for output, 9 do
    results = ex(['x' * 9, 'x' * 10, 'cut', 'bad'])
    assert ex.llm.seen == ['x' * 9, 'cut', 'bad']  # one long prompt must not fail the whole llm.chat call
    assert results[0] == [PATIENT]
    assert results[1].startswith('PromptTooLong')
    assert results[2] == f'TruncatedOutput: 3 output tokens after a 7-token prompt (max_tokens 3, max_model_len {ex.max_model_len})'
    assert results[3].startswith('ValidationError')


def test_feed_ends_with_one_marker_per_worker():
    tasks, results = queue.Queue(), queue.Queue()
    feed(iter([(0, 'a'), (1, 'b')]), tasks, results, n_workers=3, stopping=threading.Event())
    assert [tasks.get_nowait() for _ in range(5)] == [(0, 'a'), (1, 'b'), None, None, None]
    assert results.empty()


def test_feed_reports_input_errors():
    # Used to end the feeder thread silently, leaving the workers waiting forever
    def chunks():
        yield 0, 'a'
        raise UnicodeDecodeError('utf-8', b'\xa4', 0, 1, 'invalid start byte')

    tasks, results = queue.Queue(), queue.Queue()
    feed(chunks(), tasks, results, n_workers=2, stopping=threading.Event())
    assert tasks.get_nowait() == (0, 'a') and tasks.empty()  # no end markers; the main process stops the workers
    kind, _, message = results.get_nowait()
    assert kind == 'input_error' and message.startswith('UnicodeDecodeError')


def test_feed_gives_up_when_stopping():
    stopping = threading.Event()
    stopping.set()
    tasks = queue.Queue(maxsize=1)
    feed(iter([(0, 'a')]), tasks, queue.Queue(), n_workers=1, stopping=stopping)  # returns rather than waiting on the queue
    assert tasks.empty()


@pytest.mark.parametrize('output', [
    '<|channel|>analysis<|message|>Find names.<|end|><|start|>assistant<|channel|>final <|constrain|>json<|message|>{"spans": []}<|return|>',
    '<|channel|>final json<|message|>{"spans": []}<|end|>',
    '<|channel|>final<|message|>{"spans": []}',
])
def test_harmony_final(output):
    assert harmony_final(output) == '{"spans": []}'
