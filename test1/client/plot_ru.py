import json
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import os

# 【关键设置】确保俄文字母（西里尔字母）能正常显示
plt.rcParams['font.sans-serif'] = ['Arial', 'DejaVu Sans', 'Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False

# 路径配置
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(os.path.dirname(CURRENT_DIR), "results")


def plot_exp1():
    """实验 1: 请求长度 与 TTFT"""
    jsonl_path = os.path.join(RESULTS_DIR, "exp1.jsonl")
    if not os.path.exists(jsonl_path):
        print("未找到 exp1.jsonl，跳过实验 1 画图。")
        return

    data = []
    with open(jsonl_path, 'r', encoding='utf-8') as f:
        for line in f:
            data.append(json.loads(line))
    df = pd.DataFrame(data)

    grouped = df.groupby('target_length')
    stats = grouped['ttft_s'].agg(['median', 'min', 'max']).reset_index()

    plt.figure(figsize=(10, 6))
    plt.plot(stats['target_length'], stats['median'], marker='o', color='blue', label='Медиана TTFT')  # 中位数
    plt.fill_between(stats['target_length'], stats['min'], stats['max'], color='blue', alpha=0.2,
                     label='Диапазон (Min-Max)')  # 范围

    plt.title('Эксперимент 1: Время до первого токена (TTFT) в зависимости от длины запроса', fontsize=14)
    plt.xlabel('Длина запроса (токены)', fontsize=12)
    plt.ylabel('Задержка TTFT (сек)', fontsize=12)
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.legend()

    plot_path = os.path.join(RESULTS_DIR, "exp1_ttft_ru.png")
    plt.tight_layout()
    plt.savefig(plot_path, dpi=300)
    plt.close()
    print(f"Эксперимент 1 график сохранен: {plot_path}")


def plot_exp2():
    """实验 2: 输出长度 与 总响应时间"""
    jsonl_path = os.path.join(RESULTS_DIR, "exp2.jsonl")
    if not os.path.exists(jsonl_path):
        print("未找到 exp2.jsonl，跳过实验 2 画图。")
        return

    data = []
    with open(jsonl_path, 'r', encoding='utf-8') as f:
        for line in f:
            data.append(json.loads(line))
    df = pd.DataFrame(data)

    # 使用实际输出长度作为 X 轴
    x = df['output_tokens'].values
    y = df['e2e_s'].values

    # 线性拟合
    k, b = np.polyfit(x, y, 1)

    plt.figure(figsize=(10, 6))
    plt.scatter(x, y, color='blue', label='Фактические данные', alpha=0.6)  # 实测数据

    x_fit = np.linspace(min(x), max(x), 100)
    y_fit = k * x_fit + b
    plt.plot(x_fit, y_fit, color='red', linestyle='--', label=f'Линия аппроксимации: y = {k:.4f}x + {b:.4f}')  # 拟合线

    plt.text(min(x) + (max(x) - min(x)) * 0.05, max(y) - (max(y) - min(y)) * 0.1,
             f"Наклон (TPOT) ≈ {k * 1000:.1f} мс/токен\nСдвиг (TTFT) ≈ {b:.2f} сек",
             fontsize=12, bbox=dict(facecolor='yellow', alpha=0.5))

    plt.title('Эксперимент 2: Общее время ответа в зависимости от длины вывода', fontsize=14)
    plt.xlabel('Фактическая длина вывода (токены)', fontsize=12)
    plt.ylabel('Общее время ответа (сек)', fontsize=12)
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.legend()

    plot_path = os.path.join(RESULTS_DIR, "exp2_time_vs_length_ru.png")
    plt.tight_layout()
    plt.savefig(plot_path, dpi=300)
    plt.close()
    print(f"Эксперимент 2 график сохранен: {plot_path}")


def plot_exp3():
    """实验 3: 并发数 对 吞吐量 与 延迟 的影响"""
    json_path = os.path.join(RESULTS_DIR, "exp3_summary.json")
    if not os.path.exists(json_path):
        print("未找到 exp3_summary.json，跳过实验 3 画图。")
        return

    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    df = pd.DataFrame(data)

    fig, ax1 = plt.subplots(figsize=(10, 6))
    x = df['concurrency']

    # 左Y轴：吞吐量
    color = 'tab:red'
    ax1.set_xlabel('Количество одновременных клиентов', fontsize=12)  # 并发客户端数
    ax1.set_ylabel('Пропускная способность (токенов/с)', color=color, fontsize=12)
    line1 = ax1.plot(x, df['throughput_tokens_s'], marker='o', color=color, linewidth=2,
                     label='Общая пропускная способность')
    ax1.tick_params(axis='y', labelcolor=color)
    ax1.grid(True, linestyle='--', alpha=0.6)

    # 右Y轴：TTFT
    ax2 = ax1.twinx()
    color = 'tab:blue'
    ax2.set_ylabel('Задержка TTFT (сек)', color=color, fontsize=12)
    line2 = ax2.plot(x, df['ttft_median_s'], marker='s', color=color, linestyle='--', linewidth=2, label='Медиана TTFT')
    ax2.tick_params(axis='y', labelcolor=color)

    # SLO 限制线
    slo_line = ax2.axhline(y=10, color='gray', linestyle=':', label='SLO: TTFT <= 10с')

    lines = line1 + line2 + [slo_line]
    labels = [l.get_label() for l in lines]
    ax1.legend(lines, labels, loc='upper left')

    plt.title('Эксперимент 3: Влияние числа пользователей на пропускную способность и задержку', fontsize=13)
    fig.tight_layout()

    plot_path = os.path.join(RESULTS_DIR, "exp3_tradeoff_ru.png")
    plt.savefig(plot_path, dpi=300)
    plt.close()
    print(f"Эксперимент 3 график сохранен: {plot_path}")


if __name__ == "__main__":
    print("开始生成全俄文图表...")
    plot_exp1()
    plot_exp2()
    plot_exp3()
    print("所有图表生成完毕！请前往 results 目录查看。")