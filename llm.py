import os

# Use the bundled model cost map instead of fetching it from GitHub on import (offline-friendly)
os.environ.setdefault('LITELLM_LOCAL_MODEL_COST_MAP', 'True')

import litellm

litellm.suppress_debug_info = True  # errors are reported by run.py; the help banner would break the progress bar

from deid import Span
from prompt import cook_user_prompt


def extract_spans(
    text: str,
    sys_prompt: str,
    output_model,
    model: str,
    api_base: str | None = None,
    api_key: str | None = None,
    reasoning_effort: str | None = None,
    timeout: float | None = None,
) -> list[Span]:
    kwargs = {'reasoning_effort': reasoning_effort} if reasoning_effort else {}
    response = litellm.completion(
        model=model,
        api_base=api_base,
        api_key=api_key,
        timeout=timeout,
        messages=[
            {'role': 'system', 'content': sys_prompt},
            {'role': 'user', 'content': cook_user_prompt(text)},
        ],
        response_format=output_model,
        **kwargs,
    )
    output = output_model.model_validate_json(response.choices[0].message.content)
    return [Span(p.text, p.category) for p in output.spans]
