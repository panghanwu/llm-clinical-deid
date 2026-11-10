#!/usr/bin/env bash
# Send one chat request through the LiteLLM proxy; reads LITELLM_HOST, LITELLM_API_KEY and LITELLM_MODEL from the project .env
# Usage: ./ping_litellm.sh [model] [greeting]  (model defaults to LITELLM_MODEL)
set -euo pipefail
cd "$(dirname "$0")"
set -a; source .env; set +a

MODEL=${1:-${LITELLM_MODEL:-gpt-oss-120b}}
GREETING=${2:-'Hello, anyone here?'}

# Build the JSON body in Python so quotes in the greeting are escaped properly
payload=$(python3 -c 'import json, sys; print(json.dumps({"model": sys.argv[1], "messages": [{"role": "user", "content": sys.argv[2]}]}))' "$MODEL" "$GREETING")

curl -sS --max-time 120 "$LITELLM_HOST/v1/chat/completions" \
  -H "Authorization: Bearer $LITELLM_API_KEY" \
  -H 'Content-Type: application/json' \
  -d "$payload" \
  | python3 -c 'import json, sys; r = json.load(sys.stdin); print("From " + sys.argv[1] + ": " + r["choices"][0]["message"]["content"] if "choices" in r else r)' "$MODEL"
