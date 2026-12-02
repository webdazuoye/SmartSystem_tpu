import time
import json
import os
from openai import OpenAI
from utils import build_prompt, tokenizer # 导入本地的 tokenizer

client = OpenAI(base_url="http://localhost:11434/v1", api_key="ollama")

def timed_chat(prompt, max_tokens):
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
        generated_text = "" # 用于手动统计 token

        for chunk in stream:
            if chunk.usage is not None:
                usage = chunk.usage
            if chunk.choices and chunk.choices[0].delta.content:
                now = time.perf_counter()
                t1 = t1 or now
                t_last = now
                generated_text += chunk.choices[0].delta.content

        if t1 is None or t_last is None:
            raise ValueError("未收到任何内容")

        # 【终极修复】完全依赖本地 tokenizer 统计，拒绝服务器丢包带来的影响
        n = len(tokenizer.encode(generated_text))
        # 加上 prompt 长度就是总的 input
        prompt_tokens = len(tokenizer.encode(prompt))

        return {
            "ttft_s": t1 - t0,
            "tpot_s": (t_last - t1) / (n - 1) if n > 1 else None,
            "e2e_s": t_last - t0,
            "prompt_tokens": prompt_tokens,
            "output_tokens": n
        }
    except Exception as e:
        print(f"Error: {e}")
        return None

if __name__ == "__main__":
    # 实验 2 参数设定
    fixed_input_length = 1024
    # 考虑到 CPU 性能，可以稍微调小一点最大长度，或者保留 128 并耐心等待
    output_lengths = [16, 64, 128, 256]
    results = []

    CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
    RESULTS_DIR = os.path.join(os.path.dirname(CURRENT_DIR), "results")
    os.makedirs(RESULTS_DIR, exist_ok=True)

    print("开始预热（不计入统计）...")
    timed_chat(build_prompt(fixed_input_length), 16)

    print("开始实验 2...")
    for out_len in output_lengths:
        print(f"\n测试输出长度: {out_len} tokens")
        for i in range(5):
            prompt = build_prompt(fixed_input_length)
            res = timed_chat(prompt, max_tokens=out_len)

            if res:
                # 因为强制忽略了 eos，且本地 tokenizer 计算，理应完全一致
                if res["output_tokens"] != out_len:
                    print(f"  [警告] 预期输出 {out_len}，实际本地统计 {res['output_tokens']}")

                res["target_output_length"] = out_len
                results.append(res)
                print(f"  Run {i + 1}: 总耗时 = {res['e2e_s']:.3f}s, TPOT = {res['tpot_s'] * 1000:.1f}ms")
            time.sleep(1)

    file_path = os.path.join(RESULTS_DIR, "exp2.jsonl")
    with open(file_path, "w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r) + "\n")

    print(f"\n实验 2 完成，结果已保存到 {file_path}")