import json
import multiprocessing as mp
import os
import queue
import signal
import threading
import time
from dataclasses import asdict, dataclass
from datetime import timedelta
from pathlib import Path
from typing import Callable, Iterator, Literal

from dotenv import load_dotenv

# Before huggingface_hub or vllm are imported: they read HF_HOME and HF_HUB_OFFLINE at import time
load_dotenv(Path(__file__).parent / '.env')

import pyarrow as pa
import pyarrow.parquet as pq
import tyro
from tqdm import tqdm

from deid import Span, split_text
from pipeline import Tally, describe_error, finish, prepare, to_table
from prompt import cook_pii_model, cook_system_prompt, cook_user_prompt, parse_spans
from records import count_records, iter_batches


@dataclass
class Args:
    input: Path
    """Input .txt file, directory of .txt files, .csv, or .parquet."""
    output: Path = Path('runs')
    """Output root; writes <input name>-deid/ with one part-NNNNNN.parquet per chunk. Rerunning resumes from the parts already there."""
    mode: Literal['premask', 'union', 'llm'] = 'premask'
    """premask: template masks first, LLM reads masked text; union: both read raw text, spans merged; llm: LLM only. Use run.py for template only."""
    text_column: str = 'text'
    id_column: str | None = None
    """Column used as record_id; row index if not given."""
    keep_columns: tuple[str, ...] = ()
    """Extra input columns copied to output (ignored with --masked-only)."""
    encoding: str = 'utf-8'
    """Input text encoding (e.g. cp950 for CSV)."""
    model: str | None = os.environ.get('VLLM_MODEL')
    """Hugging Face repo id or local path; defaults to VLLM_MODEL from the project .env or the shell."""
    reasoning_effort: Literal['low', 'medium', 'high'] | None = 'low'
    """Chat template variable read by gpt-oss; templates that do not use it ignore it."""
    chat_template_kwargs: str = '{}'
    """Extra chat template variables as JSON, merged over reasoning_effort, e.g. '{"enable_thinking": false}' for SmolLM3."""
    reasoning_parser: str = ''
    """vLLM reasoning parser for models that reason before answering: openai_gptoss for gpt-oss, deepseek_r1 for <think> tags. Empty: the JSON schema constrains the whole output."""
    max_model_len: int = 16384
    """Context length per request; prompts that do not fit are recorded as errors."""
    gpu_memory_utilization: float = 0.9
    """Share of GPU memory for weights and KV cache, per worker; lower it on a Mac (e.g. 0.5)."""
    max_num_seqs: int | None = None
    """Concurrent sequences per worker; vLLM default when not given."""
    max_tokens: int = 4096
    """Output token cap per request, reasoning included; truncated outputs are recorded as errors."""
    tensor_parallel_size: int = 1
    """GPUs per model replica; keep 1 when the model fits on one GPU."""
    data_parallel: int = 1
    """Model replicas, one worker process each; GPUs come from CUDA_VISIBLE_DEVICES (or 0..N-1) in groups of tensor_parallel_size."""
    max_chars: int = 8000
    """Longer texts go to the LLM in overlapping segments; spans from all segments are masked across the whole text."""
    chunk_size: int = 10000
    """Records per output part and per vLLM call."""
    overwrite: bool = False
    """Discard the parts of an earlier run in the output directory and start over."""
    masked_only: bool = False
    """Output only source_sha256 and masked_text."""
    tqdm_off: bool = False
    """Print one line per chunk instead of a tqdm progress bar, e.g. when logging to a file."""


# Settings that change the content or boundaries of the parts; a resumed run must match them
RESUME_KEYS = (
    'input', 'mode', 'text_column', 'id_column', 'keep_columns', 'encoding', 'model', 'reasoning_effort',
    'chat_template_kwargs', 'reasoning_parser', 'max_model_len', 'max_tokens', 'max_chars', 'chunk_size', 'masked_only',
)
GPT_OSS_PARSER = 'openai_gptoss'


def harmony_structural_tag(schema: dict) -> str:
    # gpt-oss answers in Harmony channels. Mirrors what vLLM's chat server does with response_format (vllm/parser/harmony.py),
    # which offline LLM.chat does not: free-form analysis first, then a final message constrained to the JSON schema
    from xgrammar import StructuralTag
    from xgrammar.structural_tag import (
        AnyTextFormat, ConstStringFormat, JSONSchemaFormat, OptionalFormat, OrFormat, SequenceFormat, TagFormat,
    )
    analysis = OptionalFormat(content=SequenceFormat(elements=[
        TagFormat(begin='<|channel|>analysis<|message|>', content=AnyTextFormat(), end='<|end|>'),
        ConstStringFormat(value='<|start|>assistant'),
    ]))
    final = OrFormat(elements=[
        TagFormat(begin=f'<|channel|>final{c}<|message|>', content=JSONSchemaFormat(json_schema=schema), end=['<|end|>', ''])
        for c in (' json', ' <|constrain|>json')
    ])
    return json.dumps(StructuralTag(format=SequenceFormat(elements=[analysis, final])).model_dump())


def harmony_final(output: str) -> str:
    # Content of the last final-channel message in raw Harmony output (special tokens kept)
    final = output.rpartition('<|channel|>final')[2].partition('<|message|>')[2]
    return final.split('<|end|>')[0].split('<|return|>')[0]


class Extractor:
    """One vLLM engine; turns LLM inputs into spans, or an error message, per input."""

    def __init__(self, args: Args):
        from vllm import LLM, SamplingParams
        from vllm.sampling_params import StructuredOutputsParams

        self.output_model = cook_pii_model()
        self.sys_prompt = cook_system_prompt(self.output_model)
        engine = {
            'model': args.model,
            'max_model_len': args.max_model_len,
            'gpu_memory_utilization': args.gpu_memory_utilization,
            'tensor_parallel_size': args.tensor_parallel_size,
            'seed': 0,
        }
        if args.max_num_seqs:
            engine['max_num_seqs'] = args.max_num_seqs
        if args.reasoning_parser:
            engine['reasoning_parser'] = args.reasoning_parser  # grammar starts after the reasoning ends
        self.llm = LLM(**engine)

        schema = self.output_model.model_json_schema()
        self.harmony = args.reasoning_parser == GPT_OSS_PARSER
        constraint = StructuredOutputsParams(structural_tag=harmony_structural_tag(schema)) if self.harmony else StructuredOutputsParams(json=schema)
        self.sampling = SamplingParams(
            temperature=0,
            max_tokens=args.max_tokens,
            structured_outputs=constraint,
            skip_special_tokens=not args.reasoning_parser,  # reasoning and answer markers are often special tokens
        )
        self.reasoner = None
        if args.reasoning_parser and not self.harmony:
            from vllm.reasoning import ReasoningParserManager
            self.reasoner = ReasoningParserManager.get_reasoning_parser(args.reasoning_parser)(self.llm.get_tokenizer())

        reasoning = {'reasoning_effort': args.reasoning_effort} if args.reasoning_effort else {}
        self.template_kwargs = {**reasoning, **json.loads(args.chat_template_kwargs)}

        # Prompts longer than the context fail the whole llm.chat call, so they are screened out beforehand
        self.tokenizer = self.llm.get_tokenizer()
        self.max_model_len = args.max_model_len

    def close(self) -> None:
        # Stop the engine process explicitly; left to interpreter exit, vLLM reports it as an unexpected exit
        engine_core = getattr(getattr(self.llm, 'llm_engine', None), 'engine_core', None)
        if engine_core is not None:
            engine_core.shutdown()

    def conversation(self, text: str) -> list[dict]:
        return [{'role': 'system', 'content': self.sys_prompt}, {'role': 'user', 'content': cook_user_prompt(text)}]

    def prompt_tokens(self, text: str) -> int:
        # Counted the way LLM.chat builds the prompt: template rendered to text, then tokenized without extra special tokens.
        # The whole prompt, since text and template tokenized apart need not add up to it
        prompt = self.tokenizer.apply_chat_template(self.conversation(text), tokenize=False, add_generation_prompt=True, **self.template_kwargs)
        return len(self.tokenizer.encode(prompt, add_special_tokens=False))

    def answer(self, output: str) -> str:
        # The JSON part of the output, without reasoning or end markers
        if self.harmony:
            return harmony_final(output)
        if self.reasoner:
            content = self.reasoner.extract_reasoning(output, None)[1]
            return content or ''
        return output

    def __call__(self, inputs: list[str]) -> list[list[Span] | str]:
        results: list = [None] * len(inputs)
        todo = []
        for i, text in enumerate(inputs):
            n = self.prompt_tokens(text)
            if n >= self.max_model_len:  # no room left for a single output token
                results[i] = f'PromptTooLong: {n} prompt tokens, max_model_len {self.max_model_len}'
            else:
                todo.append(i)
        if todo:
            outputs = self.llm.chat([self.conversation(inputs[i]) for i in todo], self.sampling, use_tqdm=False, chat_template_kwargs=self.template_kwargs)
            for i, o in zip(todo, outputs):
                c = o.outputs[0]
                if c.finish_reason == 'length':
                    # Either limit can end the output; the prompt length tells which
                    results[i] = (
                        f'TruncatedOutput: {len(c.token_ids)} output tokens after a {len(o.prompt_token_ids)}-token prompt'
                        f' (max_tokens {self.sampling.max_tokens}, max_model_len {self.max_model_len})'
                    )
                    continue
                try:
                    results[i] = parse_spans(self.answer(c.text), self.output_model)
                except Exception as e:
                    results[i] = describe_error(e)
        return results


def process_chunk(extract: Extractor, batch: pa.Table, args: Args, log: Callable[[str], None]) -> tuple[pa.Table, Tally]:
    prepared = [prepare(t, args.mode, args.max_chars) for t in batch['text'].to_pylist()]
    # All segments of the chunk go to vLLM in one call, so its scheduler stays full
    results = iter(extract([s for p in prepared for s in p.segments]))
    rows = []
    for p in prepared:
        segment_results = [next(results) for _ in p.segments]
        errors = [r for r in segment_results if isinstance(r, str)]
        row = finish(p, args.mode, None if errors else segment_results, errors[0] if errors else None)
        if row['error'] is not None:
            # Hash prefix and type only: record_id may be an MRN, and messages may echo model output with PII
            log(f'error {p.sha256[:12]}: {row["error"].split(":", 1)[0]}')
        rows.append(row)
    tally = Tally()
    tally.add_rows(rows)
    return to_table(rows, batch, args.mode, args.model, args.keep_columns, args.masked_only), tally


def part_path(out_dir: Path, k: int) -> Path:
    return out_dir / f'part-{k:06d}.parquet'


def write_part(table: pa.Table, out_dir: Path, k: int) -> None:
    # Write then rename, so an interrupted run never leaves a partial part that a resume would skip
    final = part_path(out_dir, k)
    tmp = final.with_suffix('.parquet.tmp')
    pq.write_table(table, tmp)
    tmp.rename(final)


def rechunk(batches: Iterator[pa.Table], size: int) -> Iterator[pa.Table]:
    # Exactly `size` records per chunk (last one shorter) whatever the input's row groups, so part boundaries are stable
    buffer, n = [], 0
    for b in batches:
        buffer.append(b)
        n += b.num_rows
        while n >= size:
            table = pa.concat_tables(buffer)
            yield table.slice(0, size)
            rest = table.slice(size)
            buffer, n = [rest], rest.num_rows
    if n:
        yield pa.concat_tables(buffer)


def hf_cached(repo_id: str) -> bool:
    # Same lookup order as huggingface_hub, without importing it before HF_HUB_OFFLINE is decided
    cache = os.environ.get('HF_HUB_CACHE') or os.path.join(
        os.environ.get('HF_HOME') or os.path.join(os.environ.get('XDG_CACHE_HOME') or os.path.expanduser('~/.cache'), 'huggingface'), 'hub',
    )
    snapshots = Path(cache) / f'models--{repo_id.replace("/", "--")}' / 'snapshots'
    return snapshots.is_dir() and any(snapshots.iterdir())


def check_model(model: str) -> None:
    if Path(model).expanduser().exists():
        return
    hub = os.environ.get('HF_HOME') or 'the Hugging Face default (~/.cache/huggingface)'
    if hf_cached(model):
        # Use the cache as is: no update checks, and no hanging on machines without internet
        os.environ.setdefault('HF_HUB_OFFLINE', '1')
    elif os.environ.get('HF_HUB_OFFLINE', '').lower() in ('1', 'true', 'yes', 'on'):
        raise SystemExit(f'{model} is not in the Hugging Face cache under {hub} and HF_HUB_OFFLINE is set; download it first or pass a local path')
    else:
        print(f'{model} is not in the Hugging Face cache under {hub}; vLLM will download it', flush=True)


def open_output(args: Args) -> Path:
    out_dir = args.output / f'{args.input.stem}-deid'
    manifest_path = out_dir / '_run.json'
    settings = {k: v if isinstance(v, (int, float, bool, type(None))) else str(v) for k, v in asdict(args).items() if k in RESUME_KEYS}
    settings['input'] = str(args.input.resolve())
    if args.overwrite and out_dir.exists():
        # Only files this script writes, so a mistyped --output never wipes anything else
        for f in [*out_dir.glob('part-*.parquet'), *out_dir.glob('*.tmp'), manifest_path]:
            f.unlink(missing_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    for f in out_dir.glob('*.tmp'):
        f.unlink()
    if manifest_path.exists():
        earlier = json.loads(manifest_path.read_text())
        if changed := sorted(k for k in settings.keys() | earlier.keys() if settings.get(k) != earlier.get(k)):
            raise SystemExit(f'{out_dir} holds a run with different settings ({", ".join(changed)}); rerun with the same settings to resume, or pass --overwrite')
    else:
        if any(out_dir.glob('part-*.parquet')):
            raise SystemExit(f'{out_dir} has parts but no _run.json; pass --overwrite to start over')
        manifest_path.write_text(json.dumps(settings, indent=2, ensure_ascii=False) + '\n')
    return out_dir


def feed(chunks: Iterator[tuple[int, pa.Table]], tasks, results, n_workers: int, stopping: threading.Event) -> None:
    # Workers take the next chunk when free; the bounded queue keeps input reading just ahead of them
    def put(item) -> bool:
        while not stopping.is_set():
            try:
                tasks.put(item, timeout=1)
                return True
            except queue.Full:
                pass
        return False

    try:
        for item in chunks:
            if not put(item):
                return
    except Exception as e:
        # Otherwise the workers would wait for tasks forever and the run would never end
        results.put(('input_error', None, describe_error(e)))
        return
    for _ in range(n_workers):
        put(None)


def worker(rank: int, gpus: str, args: Args, out_dir: Path, tasks, results) -> None:
    # Own process group, so the parent can stop this worker together with vLLM's engine processes
    os.setpgrp()
    os.environ['CUDA_VISIBLE_DEVICES'] = gpus  # before vllm is imported
    try:
        extract = Extractor(args)
        results.put(('ready', rank, None))
        while (task := tasks.get()) is not None:
            k, batch = task
            table, tally = process_chunk(extract, batch, args, lambda m: print(m, flush=True))
            write_part(table, out_dir, k)
            results.put(('done', rank, tally))
        extract.close()
    except BaseException as e:
        results.put(('fatal', rank, describe_error(e)))
        return
    results.put(('exit', rank, None))


def stop_workers(procs: list) -> None:
    for sig, wait in ((signal.SIGTERM, 30), (signal.SIGKILL, 10)):
        for p in procs:
            try:
                os.killpg(p.pid, sig)  # the worker and vLLM's engine processes under it
            except (ProcessLookupError, PermissionError):
                if p.is_alive():
                    p.kill() if sig == signal.SIGKILL else p.terminate()
        deadline = time.monotonic() + wait
        for p in procs:
            p.join(max(0, deadline - time.monotonic()))
        if not any(p.is_alive() for p in procs):
            return


# Guarded because data-parallel workers are spawned processes that import this file
if __name__ == '__main__':
    args = tyro.cli(Args)
    if not args.model:
        raise SystemExit('VLLM_MODEL is not set; add it to the project .env or pass --model')
    try:
        json.loads(args.chat_template_kwargs)
    except json.JSONDecodeError as e:
        raise SystemExit(f'--chat-template-kwargs is not valid JSON: {e}')
    try:
        split_text('x' * (args.max_chars + 1), args.max_chars)  # fail now rather than on every long record
    except ValueError as e:
        raise SystemExit(f'--max-chars: {e}')
    n_gpus = args.data_parallel * args.tensor_parallel_size
    visible = os.environ.get('CUDA_VISIBLE_DEVICES')
    gpu_ids = visible.split(',') if visible else [str(i) for i in range(n_gpus)]
    if args.data_parallel > 1 and len(gpu_ids) < n_gpus:
        raise SystemExit(f'{args.data_parallel} replicas × {args.tensor_parallel_size} GPUs need {n_gpus} GPUs; CUDA_VISIBLE_DEVICES lists {len(gpu_ids)}')
    try:
        # Read the first record now, so a mistyped column or a wrong encoding stops the run before the model loads
        next(iter_batches(args.input, args.text_column, args.id_column, args.keep_columns, args.encoding, 1), None)
    except Exception as e:
        raise SystemExit(f'cannot read {args.input}: {describe_error(e)}')

    check_model(args.model)
    out_dir = open_output(args)
    n_records = count_records(args.input, args.text_column, args.encoding)
    print(f'input   {args.input} ({n_records:,} records)')
    print(f'output  {out_dir}/')
    print(f'mode    {args.mode} · {args.model}' + (f' · {args.reasoning_parser}' if args.reasoning_parser else ''))
    print(f'replicas {args.data_parallel} × {args.tensor_parallel_size} GPU · chunk {args.chunk_size:,}', flush=True)

    # Parts from earlier runs, counted up front rather than by the feeder thread as it skips them
    finished = {int(p.stem.removeprefix('part-')): pq.read_metadata(p).num_rows for p in out_dir.glob('part-*.parquet')}
    n_resumed = sum(finished.values())
    tally = Tally()
    bar = tqdm(total=n_records, initial=n_resumed, unit='rec', dynamic_ncols=True, disable=args.tqdm_off)
    log = tqdm.write if not args.tqdm_off else lambda m: print(m, flush=True)

    def pending() -> Iterator[tuple[int, pa.Table]]:
        chunks = rechunk(iter_batches(args.input, args.text_column, args.id_column, args.keep_columns, args.encoding, min(args.chunk_size, 4096)), args.chunk_size)
        return ((k, batch) for k, batch in enumerate(chunks) if k not in finished)

    def report(t: Tally) -> None:
        tally.add(t)
        bar.update(t.n)
        bar.set_postfix(errors=tally.errors.total(), unmatched=tally.unmatched)
        if args.tqdm_off:
            print(tally.progress(n_records, done_before=n_resumed), flush=True)

    def interrupt(signum, frame):
        raise KeyboardInterrupt

    # kill, job schedulers and closed terminals stop the run like Ctrl-C, so workers and GPUs are always released
    signal.signal(signal.SIGTERM, interrupt)
    signal.signal(signal.SIGHUP, interrupt)

    run_start = time.perf_counter()
    procs = []
    stopping = threading.Event()  # tells the feeder thread to give up
    status = 0
    try:
        if args.data_parallel == 1:
            # In this process, so a debugger can step through it
            extract = Extractor(args)
            try:
                for k, batch in pending():
                    table, t = process_chunk(extract, batch, args, log)
                    write_part(table, out_dir, k)
                    report(t)
            finally:
                extract.close()
        else:
            ctx = mp.get_context('spawn')  # CUDA cannot be shared with forked processes
            tasks, results = ctx.Queue(maxsize=2 * args.data_parallel), ctx.Queue()
            tp = args.tensor_parallel_size
            worker_gpus = [','.join(gpu_ids[r * tp:(r + 1) * tp]) for r in range(args.data_parallel)]
            procs = [ctx.Process(target=worker, args=(r, g, args, out_dir, tasks, results)) for r, g in enumerate(worker_gpus)]
            for p in procs:
                p.start()

            threading.Thread(target=feed, args=(pending(), tasks, results, len(procs), stopping), daemon=True).start()
            alive = set(range(args.data_parallel))
            while alive:
                try:
                    kind, rank, payload = results.get(timeout=5)
                except queue.Empty:
                    if dead := [r for r in alive if not procs[r].is_alive()]:
                        raise RuntimeError(f'worker {dead[0]} exited unexpectedly (exit code {procs[dead[0]].exitcode})')
                    continue
                if kind == 'fatal':
                    raise RuntimeError(f'worker {rank}: {payload}')
                if kind == 'input_error':
                    raise RuntimeError(f'reading input: {payload}')
                if kind == 'ready':
                    log(f'worker {rank} ready (GPU {worker_gpus[rank]})')
                elif kind == 'done':
                    report(payload)
                elif kind == 'exit':
                    alive.discard(rank)
    except KeyboardInterrupt:
        status = 130
        log('interrupted; rerun the same command to resume')
    except RuntimeError as e:
        status = 1
        log(f'stopped: {e}; finished parts are kept, rerun the same command to resume')
    finally:
        stopping.set()
        bar.close()
        if procs:
            stop_workers(procs)

    elapsed = time.perf_counter() - run_start
    resumed = f' (+{n_resumed:,} from earlier runs)' if n_resumed else ''
    print(f'done: {tally.n:,} records{resumed} in {timedelta(seconds=round(elapsed))} ({tally.n / elapsed:.2f} rec/s) -> {out_dir}/')
    print(tally.summary())
    raise SystemExit(status)
