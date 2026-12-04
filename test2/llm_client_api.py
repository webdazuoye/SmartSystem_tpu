# ==========================================
# 脚本：llm_client_api.py
# 作用：调用外部 API (兼容 OpenAI 格式)
# ==========================================
import json
import requests
import time
import re

# ⚠️ 这里以 DeepSeek 为例，如果你用其他平台，请修改这三行
API_BASE = "https://api.deepseek.com/v1/chat/completions"
MODEL_NAME = "deepseek-chat"
API_KEY = "sk-d7994fbbbe9f49408b9bbfcc8a5e1616"  # 👈 换密钥

VERDICT_SCHEMA = {
    "type": "json_schema",
    "json_schema": {
        "name": "verdict",
        "strict": True,
        "schema": {
            "type": "object",
            "additionalProperties": False,
            "required": ["label", "doc_id", "sentences"],
            "properties": {
                "label": {"enum": ["SUPPORT", "CONTRADICT", "NOINFO"]},
                "doc_id": {"anyOf": [{"type": "string"}, {"type": "null"}]},
                "sentences": {"type": "array", "items": {"type": "integer"}}
            }
        }
    }
}


def extract_json(text):
    if not text: return None
    try:
        return json.loads(text)
    except:
        pass
    match = re.search(r'```(?:json)?\s*(\{.*?\})\s*```', text, re.DOTALL)
    if match:
        try:
            return json.loads(match.group(1))
        except:
            pass
    match = re.search(r'\{.*\}', text, re.DOTALL)
    if match:
        try:
            return json.loads(match.group(0))
        except:
            pass
    return None


def call_llm(prompt, use_schema=True):
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {API_KEY}"
    }

    payload = {
        "model": MODEL_NAME,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
        "max_tokens": 128
    }

    if use_schema:
        payload["response_format"] = VERDICT_SCHEMA

    start_time = time.time()
    try:
        response = requests.post(API_BASE, headers=headers, json=payload, timeout=30)
        response.raise_for_status()
        resp_json = response.json()

        raw_text = resp_json["choices"][0]["message"]["content"]
        gen_time = time.time() - start_time

        parsed_json = extract_json(raw_text)
        parse_status = "success" if parsed_json else "json_decode_error"

        return {
            "raw_response": raw_text,
            "parsed_json": parsed_json,
            "parse_status": parse_status,
            "gen_time": gen_time,
            "usage": resp_json.get("usage", {})
        }
    except Exception as e:
        return {
            "raw_response": str(e),
            "parsed_json": None,
            "parse_status": "api_error",
            "gen_time": time.time() - start_time,
            "usage": {}
        }