# Maintaining

## Versioning

`major.minor.patch`, defined once as `__version__` in [deid.py](deid.py); tag the release commit in git.

| Part | Bump when |
|---|---|
| major | Code changes that break compatibility, e.g. output columns or CLI options removed or changed |
| minor | Compatible code changes, e.g. new options or speedups |
| patch | Rule changes only: [masks.toml](masks.toml) (including added or removed categories) and the rules in [template.py](template.py) |

Same major.minor means the same code; outputs then differ only by rules. Every output records the version:

- Parquet schema metadata `llm_deid_version`, read with `pq.read_schema(path).metadata`
- `version` in `_run.json` (`run_vllm.py`); a resume refuses parts from another version

## Files

| File | Role |
|---|---|
| [run.py](run.py) | CLI: de-identify through a LiteLLM proxy |
| [run_vllm.py](run_vllm.py) | CLI: de-identify with in-process vLLM; multi-GPU, resumable |
| [run_template.py](run_template.py) | CLI: template rules only, no LLM |
| [pipeline.py](pipeline.py) | Shared flow: prefilter, segmenting, span merging, replacement, output schema |
| [deid.py](deid.py) | `__version__`, categories from masks.toml, replacement, splitting, `masked_ratio` |
| [masks.toml](masks.toml) | Categories: placeholders, descriptions, actions; the LLM prompt is built from them |
| [template.py](template.py) | Template regexes and prefilter; `python template.py [text ...]` checks them |
| [prompt.py](prompt.py) | System prompt and structured output model |
| [llm.py](llm.py) | One LiteLLM request |
| [records.py](records.py) | Streams `.txt`, `.csv`, and `.parquet` input |
| [hashing.py](hashing.py) | `hash_text()`; CLI writing a `record_id` ↔ `source_sha256` map |
| [ping_litellm.sh](ping_litellm.sh) | Checks the LiteLLM proxy, key, and model |
| `test_*.py` | Tests; no LLM or vLLM needed (`pytest -q`) |
