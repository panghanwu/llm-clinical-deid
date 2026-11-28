# LLM 病歷去識別化

中文病歷去識別化工具，有三種用法：

- **[run.py](run.py)**：呼叫現有的 LiteLLM API，適合定期、小批量處理
- **[run_vllm.py](run_vllm.py)**：以 vLLM 直接載入地端模型，可多卡平行、中斷後接續，適合大批量處理
- **[run_template.py](run_template.py)**：只跑範本規則，不需要 LLM

遮罩項目包括姓名、日期、年齡（90 歲以上）、地點、聯絡方式與各類號碼，參考 [HIPAA Safe Harbor](https://www.hhs.gov/hipaa/for-professionals/special-topics/de-identification/index.html)，另外也遮罩醫療人員姓名。完整定義見 [masks.toml](masks.toml)

識別方式結合正規表示式（範本規則）與 LLM。範本規則目前以三軍總醫院的病歷範本為主，可參考 [template.py](template.py)

> ⚠️ 規則判定與 LLM 方法依然可能漏抓，建議搭配人工審查

## 方法一：LiteLLM API（`run.py`）

透過 [LiteLLM](https://docs.litellm.ai/) proxy 呼叫已在執行的模型服務，適合已有模型 API 的環境

### 安裝

建議使用 Python 3.12 與獨立的虛擬環境：

```bash
pip install -r requirements.txt
```

### 環境參數

```bash
cp .env.example .env
```

在 `.env` 填入：

| 變數 | 說明 |
|---|---|
| `LITELLM_HOST` | proxy 位址 |
| `LITELLM_API_KEY` | API key |
| `LITELLM_MODEL` | proxy 上的模型名稱 |

### 測試連線（Optional）

送一則訊息，確認 proxy、key 與模型都正常：

```bash
./ping_litellm.sh
```

### 執行

資料格式見[準備資料](#準備資料)

```bash
python run.py --input data/notes.parquet --id-column note_id --mode union
```

- `--id-column`：作為輸出 `record_id` 的欄位，用來對回原始資料
- `--mode union`：範本規則與 LLM 都讀原文，兩邊找到的片段都會遮罩
- 大量資料可提高 `--workers`

結果寫到 `runs/notes-deid.parquet`，去識別化後的文字在 `masked_text` 欄位。輸出中的片段欄位含原始識別資訊，請比照原始資料保管

各欄位的說明寫在 parquet 檔的 schema 中（定義見 [pipeline.py](pipeline.py) 的 `FULL_SCHEMA`），可用 `pq.read_schema(path)` 查看

其他參數見 `python run.py --help`

## 方法二：地端 vLLM（`run_vllm.py`）

以 [vLLM](https://docs.vllm.ai/) 在程式中直接載入模型，結束時釋放 GPU，可多卡平行、中斷後接續，適合大批量處理

### 安裝

需要 Linux 與 NVIDIA GPU。依賴版本與 [run.py](run.py) 不同，建議另建虛擬環境：

```bash
pip install -r requirements-vllm.txt
```

### 環境參數

```bash
cp .env.example .env
```

在 `.env` 填入：

| 變數 | 說明 |
|---|---|
| `VLLM_MODEL` | Hugging Face repo id 或本地路徑 |
| `HF_HOME` | 模型快取位置 |
| `HF_HUB_OFFLINE` | 設為 `1` 時不連網，模型不在快取中會直接報錯 |

建議事先下載模型：

```bash
hf download openai/gpt-oss-120b
```

### 執行

資料格式見[準備資料](#準備資料)

```bash
python run_vllm.py --input data/notes.parquet --id-column note_id --mode union --reasoning-parser openai_gptoss --data-parallel 8
```

- `--id-column`、`--mode union`：同方法一
- `--reasoning-parser openai_gptoss`：gpt-oss 會先推理再回答，指定後結構化輸出只限制最後的答案
- `--data-parallel 8`：載入 8 份模型，每張 GPU 一份

結果寫到 `runs/notes-deid/` 資料夾，可用 `pd.read_parquet('runs/notes-deid')` 讀成一張表。中斷後以同一指令重跑會接續

其他參數見 `python run_vllm.py --help`

## 方法三：只跑範本規則（`run_template.py`）

只用 [template.py](template.py) 的正規表示式遮罩範本中有標籤的欄位，不需要 LLM

### 安裝

```bash
pip install pandas pyarrow pydantic tqdm tyro
```

### 執行

資料格式見[準備資料](#準備資料)

```bash
python run_template.py --input data/notes.parquet --id-column note_id
```

結果寫到 `runs/notes-deid.parquet`，欄位與方法一相同

其他參數見 `python run_template.py --help`

### 修改範本規則

範本規則目前以三軍總醫院的病歷範本為主，用於其他醫院時請修改 [template.py](template.py)：

- `PATTERNS` 的 key 須是 [masks.toml](masks.toml) 中的類別，打錯時程式啟動就會報錯
- 名稱以 `v` 開頭的具名群組會被遮罩，例如 `(?P<v>...)`；沒有具名群組時遮罩整段比對結果
- 共用片段（如 `NAME`、`SEP`）以 f-string 組合，regex 的大括號要寫成雙層，例如 `{{2,4}}`

## 準備資料

建議用 `.parquet`，每列一篇病歷，病歷文字放在 `text` 欄位：

| `note_id` | `text` |
|---|---|
| `A001` | 病歷內容⋯⋯ |
| `A002` | 病歷內容⋯⋯ |

也支援 `.csv`、`.txt` 檔或 `.txt` 資料夾

## LLM 方法簡述

LLM 以結構化輸出回傳病歷中每個識別資訊的逐字片段（span）與類別，不直接輸出去識別化後的全文

```json
{
  "spans": [
    {"text": "諸葛亮", "category": "NAME_PATIENT"},
    {"text": "3月5日", "category": "DATE"}
  ]
}
```

程式再於原文中找出每個片段的所有出現處，換成類別佔位符，例如 `[NAME_PATIENT]`。如此病歷的其餘內容不會被模型改動；模型回傳了原文中不存在的片段時，會記在 `unmatched_spans` 供檢查

```mermaid
flowchart LR
    A[病歷] --> B[LLM]
    P[Prompt] --> B
    B --> C[Spans]
    C --> D[程式替換]
    D --> E[去識別化病歷]
```
