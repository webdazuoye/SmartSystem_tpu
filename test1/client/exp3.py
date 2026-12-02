import asyncio
import time
import json
import os
from openai import AsyncOpenAI
from utils import build_prompt, tokenizer  # 导入本地 tokenizer 用于精准统计
import pandas as pd

# 必须使用异步客户端
client = AsyncOpenAI(base_url="http://localhost:11434/v1", api_key="ollama")


async def async_timed_chat(prompt, max_tokens):
    t0 = time.perf_counter()
    try:
        stream = await client.chat.completions.create(
            model="qwen2.5:3b",  # 确认这里是你的模型名
            messages=[{"role": "user", "content": prompt}],
            max_tokens=max_tokens,
            temperature=0,
            stream=True,
            stream_options={"include_usage": True},
            extra_body={"ignore_eos": True}
        )

        t1 = t_last = None
        generated_text = ""

        async for chunk in stream:
            if chunk.choices and chunk.choices[0].delta.content:
                now = time.perf_counter()
                t1 = t1 or now
                t_last = now
                generated_text += chunk.choices[0].delta.content

        if t1 is None or t_last is None:
            return None

        # 使用本地 tokenizer 统计实际生成的 token 数，防止服务器丢失 usage 导致报错
        n = len(tokenizer.encode(generated_text))

        return {
            "ttft_s": t1 - t0,
            "tpot_s": (t_last - t1) / (n - 1) if n > 1 else None,
            "e2e_s": t_last - t0,
            "output_tokens": n
        }
    except Exception as e:
        print(f"Error: {e}")
        return None


async def worker(worker_id, queue, results, max_tokens):
    """每个并发客户端对应一个 worker，不断从队列里抢任务执行"""
    while not queue.empty():
        prompt = await queue.get()
        res = await async_timed_chat(prompt, max_tokens)
        if res:
            res["worker_id"] = worker_id
            results.append(res)
        queue.task_done()


async def run_level(concurrency, total_requests, fixed_input_len=1024, max_out=128):
    print(f"\n>>> 测试并发级别: {concurrency} 个客户端, 总共 {total_requests} 个请求")
    queue = asyncio.Queue()
    results = []

    # 提前把请求放进队列，避免生成 Prompt 的时间干扰并发测试
    print("  正在生成测试文本...")
    for _ in range(total_requests):
        queue.put_nowait(build_prompt(fixed_input_len))

    start_time = time.perf_counter()

    # 启动指定数量的并发 worker
    tasks = []
    for i in range(concurrency):
        tasks.append(asyncio.create_task(worker(i, queue, results, max_out)))

    # 等待所有并发任务执行完毕
    await asyncio.gather(*tasks)
    total_time = time.perf_counter() - start_time

    df = pd.DataFrame(results)
    if df.empty:
        return None

    # 计算整体吞吐量 (总输出 token 数 / 总耗时)
    total_output_tokens = df['output_tokens'].sum()
    throughput = total_output_tokens / total_time

    # 计算延迟中位数
    ttft_median = df['ttft_s'].median()
    tpot_median = df['tpot_s'].median()

    return {
        "concurrency": concurrency,
        "total_time_s": total_time,
        "throughput_tokens_s": throughput,
        "ttft_median_s": ttft_median,
        "tpot_median_s": tpot_median
    }


async def main():
    # 实验指导书要求 CPU 测试 1, 2, 4 个并发
    concurrency_levels = [1, 2, 4]
    summary_results = []

    print("开始预热...")
    await async_timed_chat(build_prompt(128), 16)

    for c in concurrency_levels:
        # 每个级别的总请求数：max(16, 4 * c)
        total_reqs = max(16, 4 * c)
        res = await run_level(c, total_reqs)
        if res:
            summary_results.append(res)
            print(
                f"  完成! 吞吐: {res['throughput_tokens_s']:.2f} t/s, TTFT中位数: {res['ttft_median_s']:.2f}s, TPOT中位数: {res['tpot_median_s'] * 1000:.1f}ms")

    # 保存结果
    CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
    RESULTS_DIR = os.path.join(os.path.dirname(CURRENT_DIR), "results")
    file_path = os.path.join(RESULTS_DIR, "exp3_summary.json")

    with open(file_path, "w", encoding="utf-8") as f:
        json.dump(summary_results, f, indent=4)

    print(f"\n实验 3 完成，汇总结果已保存到 {file_path}")


if __name__ == "__main__":
    asyncio.run(main())