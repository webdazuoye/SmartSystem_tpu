import json
import pandas as pd
import matplotlib.pyplot as plt
import os

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(os.path.dirname(CURRENT_DIR), "results")
JSONL_PATH = os.path.join(RESULTS_DIR, "exp3_summary.json")


def main():
    with open(JSONL_PATH, 'r', encoding='utf-8') as f:
        data = json.load(f)

    df = pd.DataFrame(data)

    fig, ax1 = plt.subplots(figsize=(10, 6))

    # X轴：并发数
    x = df['concurrency']

    # 左Y轴：吞吐量 (Tokens/s) - 红色折线
    color = 'tab:red'
    ax1.set_xlabel('并发客户端数', fontsize=12)
    ax1.set_ylabel('吞吐量 (Tokens/s)', color=color, fontsize=12)
    line1 = ax1.plot(x, df['throughput_tokens_s'], marker='o', color=color, linewidth=2, label='系统总吞吐量')
    ax1.tick_params(axis='y', labelcolor=color)
    ax1.grid(True, linestyle='--', alpha=0.6)

    # 右Y轴：延迟 (TTFT 中位数) - 蓝色折线
    ax2 = ax1.twinx()
    color = 'tab:blue'
    ax2.set_ylabel('TTFT 延迟 (秒)', color=color, fontsize=12)
    line2 = ax2.plot(x, df['ttft_median_s'], marker='s', color=color, linestyle='--', linewidth=2, label='TTFT 中位数')
    ax2.tick_params(axis='y', labelcolor=color)

    # 合并图例
    lines = line1 + line2
    labels = [l.get_label() for l in lines]
    ax1.legend(lines, labels, loc='upper left')

    # 添加一条 SLO 限制线 (假设目标 TTFT < 10s 算及格)
    ax2.axhline(y=10, color='gray', linestyle=':', label='SLO: TTFT <= 10s')

    plt.title('实验 3: 并发数对吞吐量与延迟的影响', fontsize=14)
    fig.tight_layout()

    plot_path = os.path.join(RESULTS_DIR, "exp3_tradeoff.png")
    plt.savefig(plot_path, dpi=300)
    print(f"图已保存至: {plot_path}")
    plt.show()


if __name__ == "__main__":
    main()
