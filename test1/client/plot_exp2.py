import json
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import os

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(os.path.dirname(CURRENT_DIR), "results")
JSONL_PATH = os.path.join(RESULTS_DIR, "exp2.jsonl")


def main():
    data = []
    with open(JSONL_PATH, 'r', encoding='utf-8') as f:
        for line in f:
            data.append(json.loads(line))

    df = pd.DataFrame(data)

    # 使用实际生成的 token 数作为 X 轴
    x = df['output_tokens'].values
    y = df['e2e_s'].values

    plt.figure(figsize=(10, 6))

    # 画散点图，不同设定的长度用不同颜色
    for target_len in df['target_output_length'].unique():
        subset = df[df['target_output_length'] == target_len]
        plt.scatter(subset['output_tokens'], subset['e2e_s'],
                    label=f'设定长度 {target_len} (实际生成 {subset["output_tokens"].iloc[0]})',
                    alpha=0.7, s=60)

    # 为了看得清楚，我们不去拟合那条被带歪的线了
    # 而是画一条“理想参考线” (假设 TPOT = 28ms, TTFT = 6.6s)
    x_fit = np.linspace(0, 120, 100)
    y_fit = 6.6 + (x_fit - 1) * 0.028
    plt.plot(x_fit, y_fit, color='red', linestyle='--', label='理论耗时线 (TTFT=6.6s, TPOT=28ms)')

    plt.title('实验 2: 总响应时间 与 实际输出长度的关系', fontsize=14)
    plt.xlabel('实际输出长度 (Tokens)', fontsize=12)
    plt.ylabel('总响应时间 (秒)', fontsize=12)
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.legend()

    # 在图上加一段文字说明
    #plt.text(10, 8.8,
            # "注意：由于 Ollama 不支持 ignore_eos，\n模型在 101 tokens 处自然停止。\n部分 101 请求的 TTFT 异常偏小，\n导致实际耗时低于理论线，\n这反映了 CPU 调度的波动。",
            # fontsize=11, bbox=dict(facecolor='white', alpha=0.8, edgecolor='gray'))

    plot_path = os.path.join(RESULTS_DIR, "exp2_time_vs_length_final.png")
    plt.tight_layout()
    plt.savefig(plot_path, dpi=300)
    print(f"最终图表已保存至: {plot_path}")
    plt.show()


if __name__ == "__main__":
    main()