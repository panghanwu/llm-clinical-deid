# LLM 去識別化

中文病歷的去識別化工具，依循 HIPAA Safe Harbor（45 CFR 164.514(b)(2)）。

每篇病歷依序經過三個步驟：

1. **範本前處理**：用正規表示式比對醫院病歷範本中有標籤的欄位。
2. **LLM 擷取片段**：由 vLLM 提供、經 LiteLLM proxy 呼叫的 gpt-oss-120b，以結構化輸出逐字回傳每個識別資訊及其類別。
3. **佔位符替換**：每個片段在全文中的每一處都換成所屬類別的佔位符，例如 `[NAME_PATIENT]`、`[DATE]`。

| 檔案 | 功能 |
|---|---|
| `run.py` | 命令列工具：讀取病歷、同時發出多個 LLM 請求執行整個流程、輸出 parquet |
| `masks.py` | 類別、佔位符、處理方式與範本規則，全部集中在這裡定義 |
| `deid.py` | 規則編譯與檢查、`prefilter()`、`apply_rules()`、`split_text()`、`masked_ratio()` |
| `prompt.py` | 系統 prompt 與結構化輸出模型 |
| `llm.py` | 透過 LiteLLM 發出一次 LLM 請求並回傳片段 |
| `records.py` | 分批串流讀取 `.txt`、資料夾、`.csv`、`.parquet` 輸入 |
| `hashing.py` | `hash_text()`，以及產生 `record_id` 與 `source_sha256` 對照表的命令列工具 |
| `test_deid.py` | 規則、替換、分段與 `masked_ratio` 的測試 |
| `ping_litellm.sh` | 送一則訊息給 LiteLLM proxy，確認連線、key 與模型都正常 |

## 安裝

```bash
conda create -n llm-deid python=3.12
conda activate llm-deid
pip install -r requirements.txt
cp .env.example .env
```

接著在 `.env` 填入 `LITELLM_API_KEY`，並把 `MODEL_NAME` 改成該 proxy 上的模型名稱。`run.py` 會從 `.env`（已列入 `.gitignore`）讀取 `LITELLM_HOST`（預設 `http://127.0.0.1:4000`）、`LITELLM_API_KEY` 與 `MODEL_NAME`（預設 `gpt-oss-120b`）；shell 中已設定的環境變數優先，`--litellm-host`、`--litellm-api-key`、`--model` 又優先於兩者。

## 模型伺服器

除了 `template` 模式，其他模式都需要先啟動 vLLM 與 LiteLLM proxy。這台伺服器的啟動腳本放在 `~/peter/litellm`：

1. 啟動 vLLM，等畫面出現 `is ready` 與模型的自我介紹：`~/peter/litellm/vllm-gpt-oss-120b.sh`
2. 在另一個終端機啟動 proxy：`conda activate litellm && ~/peter/litellm/start.sh`
3. 確認兩者都已就緒：

```bash
curl -sf http://127.0.0.1:8000/health && echo 'vLLM ok'
curl -s http://127.0.0.1:4000/health/liveliness
```

在其他機器上執行時，可以用 `ping_litellm.sh` 確認連得到 proxy、key 正確且模型會回話。它會讀 `.env` 的 `LITELLM_HOST`、`LITELLM_API_KEY` 與 `MODEL_NAME`，兩個參數都可省略，預設為 `MODEL_NAME` 與 `Hello, anyone here?`：

```bash
./ping_litellm.sh gpt-oss-120b '你好，有人在嗎？'
```

## 執行

```bash
python run.py --input data/notes.parquet
```

輸出為 `runs/notes-deid.parquet`，執行時進度條會顯示錯誤與 unmatched 筆數。

Big5 編碼的 CSV，指定 ID 欄位，並把兩個輸入欄位帶到輸出：

```bash
python run.py --input data/notes.csv --encoding cp950 --id-column note_id --keep-columns text dept
```

大量資料：提高同時請求數，並改成每批印一行進度：

```bash
python run.py --input data/notes.parquet --workers 64 --tqdm-off 2>&1 | tee runs/notes.log
```

只用範本規則（不需要 LLM 與 API key），輸入為整個資料夾的 `.txt`：

```bash
python run.py --input data/notes/ --mode template
```

| 參數 | 預設值 | 說明 |
|---|---|---|
| `--input` | 必填 | `.txt` 檔、`.txt` 資料夾、`.csv` 或 `.parquet` |
| `--output` | `runs` | 輸出資料夾；寫入 `<輸入檔名>-deid.parquet`，每次執行都會覆寫 |
| `--mode` | `premask` | 見[模式](#模式) |
| `--text-column` | `text` | 病歷文字所在的欄位 |
| `--id-column` | 列號 | 作為 `record_id` 的欄位；`.txt` 輸入則用檔案路徑 |
| `--keep-columns` | 無 | 原樣複製到輸出的輸入欄位，沿用原名稱 |
| `--encoding` | `utf-8` | 輸入編碼，例如 `cp950` |
| `--model` | `.env` 的 `MODEL_NAME` | LiteLLM proxy 設定檔中的 `model_name` |
| `--reasoning-effort` | `low` | `low`、`medium` 或 `high` |
| `--workers` | `8` | 同時發出的 LLM 請求數 |
| `--timeout` | `300` | 每次請求的秒數上限；client 會再重試兩次，仍逾時則該筆記為錯誤 |
| `--max-chars` | `8000` | 超過此字元數的病歷會分段送出，見[長文分段](#長文分段) |
| `--masked-only` | 關 | 只輸出 `source_sha256` 與 `masked_text` |
| `--tqdm-off` | 關 | 每批印一行進度，取代進度條，適合把輸出存成記錄檔 |

`python run.py --help` 會列出所有參數。執行中斷（Ctrl-C）時，已寫入的批次會保留。

吞吐量參考（這台伺服器、每篇約 550 token）：預設 8 個 workers 每秒約 0.3 筆，64 個約 0.8 筆，96 個約 0.95 筆。同時請求超過約 100 個時，瓶頸在 client 的連線池，再增加 workers 也不會更快。

### 模式

| `--mode` | 範本規則 | LLM |
|---|---|---|
| `premask`（預設） | 先遮罩 | 讀遮罩後的文字 |
| `union` | 讀原文 | 讀原文；兩邊找到的片段都會套用 |
| `template` | 唯一步驟 | — |
| `llm` | — | 唯一步驟 |

### 長文分段

超過 `--max-chars` 字元的病歷會分段送給 LLM：相鄰段落重疊 200 字元，並盡量在換行處切開。任一段找到的片段都會套用到整篇病歷。

## 輸出

每筆輸入對應一列，順序與輸入相同：

| 欄位 | 說明 |
|---|---|
| `source_sha256` | 原文去除頭尾空白後的 SHA-256（`hashing.hash_text`） |
| `masked_text` | 去識別化後的文字；出錯時為 null |
| `masked_ratio` | 原文字元被佔位符取代的比例，0.0–1.0（`age_cap` 保留的年齡算未遮罩）；同一檔案中的離群值可能代表輸出異常；出錯時為 null |
| `record_id` | 來自 `--id-column`、檔案路徑（`.txt`）或列號 |
| `mode`、`model` | 執行設定 |
| `template_spans`、`llm_spans` | 偵測到的片段（`text`、`category`），內容為原始值 |
| `unmatched_spans` | 在 LLM 讀到的文字中找不到完全相同字串的片段，因此沒有被遮罩；通常是模型改動了空白或罕用字，需要檢查 |
| `elapsed_s` | 該筆花費的秒數 |
| `error` | 例外類型與訊息；成功時為 null |
| 保留欄位 | 來自 `--keep-columns`，放在最後 |

加上 `--masked-only` 時，只會寫出 `source_sha256` 與 `masked_text`。

`--keep-columns` 可以保留病歷文字欄位本身（例如 `text`），但欄位名稱不能和輸出欄位相同（例如 `record_id`），否則檔案會有兩個同名欄位，pandas 無法讀取。

`runs/` 與 `*.parquet` 已列入 `.gitignore`，因為片段欄位與保留的原文欄位含有原始值。

要把結果對回原始資料（例如用 `--masked-only` 輸出時）：

```bash
python hashing.py --input data/notes.csv --id-column note_id --output data/hash_map.parquet
```

它會為每筆資料寫出 `record_id` 與 `source_sha256`，讀取與雜湊方式和 `run.py` 完全相同。

## 遮罩類別

定義在 `masks.py`。prompt、結構化輸出模型與範本規則都由它產生，`deid.py` 在 import 時會檢查它的格式。

| 類別 | 佔位符 | 涵蓋範圍 |
|---|---|---|
| `NAME_PATIENT` | `[NAME_PATIENT]` | 病人姓名 |
| `NAME_CLINICIAN` | `[NAME_CLINICIAN]` | 所有醫療人員姓名 |
| `NAME_OTHER` | `[NAME_OTHER]` | 其他人名（家屬、照顧者、第三方）；雇主或工作單位名稱 |
| `CONTACT` | `[CONTACT]` | 電話、傳真、電子郵件、網址、IP 位址、社群媒體帳號 |
| `DATE` | `[DATE]` | 與病人相關、比「年」更細的日期，包含年月、月日與只有月份的寫法 |
| `AGE` | `[AGE_90+]` | 90 歲以上及無法解析的年齡；未滿 90 歲保留原文（`action: age_cap`） |
| `LOCATION` | `[LOCATION]` | 小於國家的地理區域：地址、街道、行政區、縣市、郵遞區號 |
| `ID` | `[ID]` | 可識別的號碼或代碼：身分證字號、居留證號、病歷號、健保卡號、帳號、證照號碼、車牌、裝置序號等 |

範本規則是寫在各類別底下的正規表示式。規則會遮罩名稱以 `v` 開頭的具名群組，沒有具名群組時則遮罩整段比對結果；`${NAME}` 會代入檔案底部定義的共用正規表示式。詳見 `masks.py` 開頭的註解。

## 測試

```bash
pip install pytest
pytest -q
```

測試不會呼叫 LLM，所有測試資料都是模擬資料。
