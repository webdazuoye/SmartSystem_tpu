# ==========================================
# 脚本：llm_client.py
# 作用：调用 Ollama 原生接口，容错解析 JSON
# ==========================================
import json
import requests
import time
import re

API_BASE = "http://localhost:11434/api/chat"
MODEL_NAME = "llama3.2:3b"

VERDICT_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["label", "doc_id", "sentences"],
    "properties": {
        "label": {"enum": ["SUPPORT", "CONTRADICT", "NOINFO"]},
        "doc_id": {"anyOf": [{"type": "string"}, {"type": "null"}]},
        "sentences": {"type": "array", "items": {"type": "integer"}}
    }
}


def extract_json(text):
    """从混乱的文本中提取 JSON 字符串"""
    if not text: return None
    # 1. 尝试直接解析
    try:
        return json.loads(text)
    except:
        pass

    # 2. 尝试提取 Markdown 代码块中的 JSON
    match = re.search(r'```(?:json)?\s*(\{.*?\})\s*```', text, re.DOTALL)
    if match:
        try:
            return json.loads(match.group(1))
        except:
            pass

    # 3. 尝试提取文本中第一个 { 到最后一个 } 之间的内容
    match = re.search(r'\{.*\}', text, re.DOTALL)
    if match:
        try:
            return json.loads(match.group(0))
        except:
            pass

    return None


def call_llm(prompt, use_schema=True):
    headers = {"Content-Type": "application/json"}

    payload = {
        "model": MODEL_NAME,
        "messages": [{"role": "user", "content": prompt}],
        "stream": False,
        "options": {
            "temperature": 0.0,
            "num_predict": 256  # 稍微放宽一点，防止 JSON 没输出完被截断
        }
    }

    if use_schema:
        payload["format"] = VERDICT_SCHEMA

    start_time = time.time()
    try:
        response = requests.post(API_BASE, headers=headers, json=payload, timeout=60)
        response.raise_for_status()
        resp_json = response.json()

        raw_text = resp_json["message"]["content"]
        gen_time = time.time() - start_time

        # 👇 使用提纯函数
        parsed_json = extract_json(raw_text)
        parse_status = "success" if parsed_json else "json_decode_error"

        return {
            "raw_response": raw_text,
            "parsed_json": parsed_json,
            "parse_status": parse_status,
            "gen_time": gen_time,
            "usage": {
                "prompt_tokens": resp_json.get("prompt_eval_count", 0),
                "completion_tokens": resp_json.get("eval_count", 0)
            }
        }

    except Exception as e:
        return {
            "raw_response": str(e),
            "parsed_json": None,
            "parse_status": "api_error",
            "gen_time": time.time() - start_time,
            "usage": {}
        }