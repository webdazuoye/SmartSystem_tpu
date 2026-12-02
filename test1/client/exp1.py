import time
import json
import os
from openai import OpenAI
from utils import build_prompt

client = OpenAI(base_url="http://localhost:11434/v1", api_key="ollama")


def timed_chat(prompt, max_tokens=16):
    messages = [{"role": "user", "content": prompt}]
    t0 = time.perf_counter()

    try:
        stream = client.chat.completions.create(
            model="qwen2.5:3b",
            messages=messages,
            max_tokens=max_tokens,
            temperature=0,
            stream=True,
            stream_options={"include_usage": True},
            extra_body={"ignore_eos": True}
        )

        t1 = t_last = None
        usage = None

        for chunk in stream:
            if chunk.usage is not None:
                usage = chunk.usage
            if chunk.choices and chunk.choices[0].delta.content:
                now = time.perf_counter()
                t1 = t1 or now
                t_last = now

        n = usage.completion_tokens
        return {
            "ttft_s": t1 - t0,
            "tpot_s": (t_last - t1) / (n - 1) if n > 1 else None,
            "e2e_s": t_last - t0,
            "prompt_tokens": usage.prompt_tokens,
            "output_tokens": n
        }
    except Exception as e:
        print(f"Error: {e}")
        return None


if __name__ == "__main__":
    # CPU 长度设定（根据文档建议）
    lengths = [128, 512, 1024, 2048, 4096]
    results = []

    # 确保结果目录存在
    os.makedirs("../results", exist_ok=True)

    print("开始预热（不计入统计）...")
    timed_chat(build_prompt(128))

    print("开始实验 1...")
    for length in lengths:
        print(f"\n测试长度: {length} tokens")
        for i in range(5):  # 每个长度测 5 次
            prompt = build_prompt(length)
            res = timed_chat(prompt)
            if res:
                res["target_length"] = length
                results.append(res)
                print(f"  Run {i + 1}: TTFT = {res['ttft_s']:.3f}s, Prompt Tokens = {res['prompt_tokens']}")
            time.sleep(1)  # 稍微等待，防止 CPU 过热降频

    # 保存结果
    with open("../results/exp1.jsonl", "w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r) + "\n")

    print("\n实验 1 完成，结果已保存到 results/exp1.jsonl")