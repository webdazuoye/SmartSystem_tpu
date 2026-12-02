import json
import pandas as pd
import matplotlib.pyplot as plt
import os

# 设置中文字体，防止图表里的中文显示成方块
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False

# 获取路径
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(os.path.dirname(CURRENT_DIR), "results")
JSONL_PATH = os.path.join(RESULTS_DIR, "exp1.jsonl")


def main():
    # 1. 读取数据
    data = []
    with open(JSONL_PATH, 'r', encoding='utf-8') as f:
        for line in f:
            data.append(json.loads(line))

    df = pd.DataFrame(data)

    # 按设定的目标长度分组（这里也可以用 prompt_tokens，为了图表清晰用 target_length）
    grouped = df.groupby('target_length')

    # 计算统计量：中位数、最小值、最大值
    stats = grouped['ttft_s'].agg(['median', 'min', 'max']).reset_index()

    # 计算 Prefill 速度 (tokens/s) = 目标长度 / 首 Token 时间
    # 注意：实际消耗的时间是 TTFT，实际处理的 token 是 prompt_tokens（因为有 ID 和指令）
    # 这里我们用 prompt_tokens / ttft_s 来计算更准确的速度
    speed_stats = grouped.apply(lambda x: pd.Series({
        'prefill_speed': x['prompt_tokens'].median() / x['ttft_s'].median()
    })).reset_index()

    # ==========================================
    # 图 1：TTFT 与 请求长度的关系
    # ==========================================
    plt.figure(figsize=(10, 6))

    # 画中位数曲线
    plt.plot(stats['target_length'], stats['median'], marker='o', color='blue', label='TTFT 中位数')

    # 画范围（阴影区域）
    plt.fill_between(stats['target_length'], stats['min'], stats['max'], color='blue', alpha=0.2,
                     label='TTFT 范围 (Min-Max)')

    plt.title(' TTFT 与 请求长度 的关系 (CPU)', fontsize=14)
    plt.xlabel('请求长度 (Target Tokens)', fontsize=12)
    plt.ylabel('TTFT (秒)', fontsize=12)
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.legend()

    # 保存图 1
    plot1_path = os.path.join(RESULTS_DIR, "exp1_ttft.png")
    plt.tight_layout()
    plt.savefig(plot1_path, dpi=300)
    print(f"图 1 已保存至: {plot1_path}")
    plt.show()

    # ==========================================
    # 图 2：Prefill 速度与 请求长度的关系
    # ==========================================
    plt.figure(figsize=(10, 6))

    plt.plot(speed_stats['target_length'], speed_stats['prefill_speed'], marker='s', color='green', linestyle='-')

    plt.title(' Prefill 速度 与 请求长度 的关系', fontsize=14)
    plt.xlabel('请求长度 (Target Tokens)', fontsize=12)
    plt.ylabel('Prefill 速度 (Tokens/s)', fontsize=12)
    plt.grid(True, linestyle='--', alpha=0.6)

    # 保存图 2
    plot2_path = os.path.join(RESULTS_DIR, "exp1_prefill_speed.png")
    plt.tight_layout()
    plt.savefig(plot2_path, dpi=300)
    print(f"图 2 已保存至: {plot2_path}")
    plt.show()


if __name__ == "__main__":
    main()