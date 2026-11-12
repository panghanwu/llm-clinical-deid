import json

from pydantic import BaseModel, Field
from typing import Literal

from deid import Span
from masks import CATEGORIES


PROMPT = """
You are a de-identification assistant for clinical notes. Find all text spans belonging to the categories below, and return the verbatim text and category for each.

## Categories
{categories}

## Rules
- Only return spans matching the categories above; return nothing else.
- Each span must be copied verbatim from the input notes — preserve the original characters exactly, including 全形／半形; do not rewrite, normalize, punctuate, or translate.
- 欄位標籤（如「姓名：」「醫師：」）與職稱（醫師、護理師、主任）可用於判斷類別，但一律不回傳。
- 中文姓名為姓氏在前，通常 2–4 個字；請完整回傳姓名本身，不要多帶字也不要少帶字。
- 所有與病人相關、比「年」更細的日期（生日、入出院日、就診日、檢查／手術日、死亡日等）都標記為 DATE，包含年月、月日或僅有月份的寫法；只有年份者不回傳。
- 年齡一律標記為 AGE（病人、家屬或其他人皆同），回傳完整數字與單位；是否遮罩由後處理決定。
- 雇主、工作單位名稱標記為 NAME_OTHER；一般職業或產業描述（如「計程車司機」）不回傳。
- Return each distinct PII string once, even if it appears multiple times in the notes.
- If no matching content is found, return an empty spans array — do not force a match.

## Output format
Reply with a JSON object that follows this schema:
{schema}
""".strip()


def cook_system_prompt(output_model) -> str:
    pii = '\n'.join(f'- {c["key"]}: {c["description"]}' for c in CATEGORIES)
    # Shown in the prompt because structured output only constrains decoding; the model never sees the schema otherwise.
    # No code fence, so the model is not led to open its reply with one
    schema = json.dumps(output_model.model_json_schema(), ensure_ascii=False, indent=2)
    return PROMPT.format(categories=pii, schema=schema)

def cook_user_prompt(note_text: str) -> str:
    return f'請找出以下病歷中的所有個資：\n\n{note_text}'

def cook_pii_model():
    keys = tuple(c['key'] for c in CATEGORIES)
    Category = Literal[keys]

    class PII(BaseModel):
        text: str = Field(description='The exact PII text as it appears verbatim in the input notes. Do not rewrite, translate, or add/remove punctuation.')
        category: Category = Field(description='The PII category this text belongs to, one of those listed under "Categories".')
        # basis: str | None = Field(description=...)

    # Object root, required by OpenAI-style json_schema response_format
    class Output(BaseModel):
        spans: list[PII] = Field(description='All PII spans found in the input notes; empty if none.')

    return Output

def parse_spans(content: str, output_model) -> list[Span]:
    # Validates the model's JSON answer against cook_pii_model(); raises on malformed or off-schema output
    output = output_model.model_validate_json(content)
    return [Span(p.text, p.category) for p in output.spans]
