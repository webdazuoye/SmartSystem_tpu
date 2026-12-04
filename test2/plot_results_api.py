# ==========================================
# 脚本：plot_results_api.py
# 作用：生成 API 版本的漂亮图表
# ==========================================
import os
import json
import matplotlib.pyplot as plt
import numpy as np
from config import RESULTS_DIR, DATA_DIR
from data_utils import load_jsonl, claim_label

plt.rcParams.update({'font.size': 12, 'axes.titlesize': 14, 'axes.labelsize': 12})
plt.style.use('seaborn-v0_8-whitegrid')


def plot_all():
    claims = load_jsonl(os.path.join(DATA_DIR, "claims_dev.jsonl"))
    id_to_gold = {c["id"]: claim_label(c) for c in claims if claim_label(c)}

    with open(os.path.join(RESULTS_DIR, "exp1_results_api.json"), "r") as f:
        exp1_data = json.load(f)
    with open(os.path.join(RESULTS_DIR, "exp2_results_api.json"), "r") as f:
        exp2_data = json.load(f)

    exp1_main = exp1_data["main"]
    exp1_oracle = exp1_data["oracle"]
    exp2_k1 = exp2_data["k=1"]
    exp2_k5 = exp2_data["k=5"]

    # 👇 重写计算准确率的函数，防止语法错误
    def calc_exp2_acc(res_list):
        correct = sum(1 for item in res_list if item["eval"]["is_correct_label"])
        return correct / len(res_list) if res_list else 0

    # 图 2：准确率对比
    acc_llm = sum(1 for item in exp1_main if item["mode_llm_only"]["eval"]["is_correct_label"]) / len(exp1_main)
    acc_rag_3 = sum(1 for item in exp1_main if item["mode_rag"]["eval"]["is_correct_label"]) / len(exp1_main)

    acc_rag_1 = calc_exp2_acc(exp2_k1)
    acc_rag_5 = calc_exp2_acc(exp2_k5)

    acc_oracle = sum(1 for item in exp1_oracle if item["mode_oracle"]["eval"]["is_correct_label"]) / len(exp1_oracle)

    modes = ['LLM-only', 'RAG (k=1)', 'RAG (k=3)', 'RAG (k=5)', 'Oracle']
    accs = [acc_llm, acc_rag_1, acc_rag_3, acc_rag_5, acc_oracle]
    colors = ['#95a5a6', '#3498db', '#3498db', '#3498db', '#e74c3c']

    plt.figure(figsize=(10, 5))
    bars = plt.bar(modes, accs, color=colors)
    plt.title("Accuracy Comparison across Modes (API)")
    plt.ylabel("Accuracy")
    plt.ylim(0, 1.0)
    for bar in bars:
        plt.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02, f"{bar.get_height():.2%}", ha='center')
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "plot2_accuracy_api.png"), dpi=300)
    plt.close()

    # 图 3：转移矩阵饼图
    fixed, broken, both_correct, both_wrong = 0, 0, 0, 0
    for item in exp1_main:
        eval_only = item["mode_llm_only"]["eval"]
        eval_rag = item["mode_rag"]["eval"]
        if not eval_only["is_correct_label"] and eval_rag["is_correct_label"]:
            fixed += 1
        elif eval_only["is_correct_label"] and not eval_rag["is_correct_label"]:
            broken += 1
        elif eval_only["is_correct_label"] and eval_rag["is_correct_label"]:
            both_correct += 1
        else:
            both_wrong += 1

    labels = ['Fixed by RAG', 'Broken by RAG', 'Both Correct', 'Both Wrong']
    sizes = [fixed, broken, both_correct, both_wrong]
    colors_pie = ['#2ecc71', '#e74c3c', '#3498db', '#bdc3c7']

    active_labels = [l for l, s in zip(labels, sizes) if s > 0]
    active_sizes = [s for s in sizes if s > 0]
    active_colors = [c for c, s in zip(colors_pie, sizes) if s > 0]

    plt.figure(figsize=(8, 8))
    plt.pie(active_sizes, labels=active_labels, colors=active_colors, autopct='%1.1f%%', startangle=140,
            wedgeprops={'edgecolor': 'white'})
    plt.title("Impact of RAG on LLM Predictions (API)")
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "plot3_transition_api.png"), dpi=300)
    plt.close()

    # 图 4：错误归因（水平柱状图）
    error_stages = {}
    for item in exp1_main:
        eval_rag = item["mode_rag"]["eval"]
        if not eval_rag["is_correct_label"]:
            stage = eval_rag.get("error_stage", "Unknown")
            if stage.startswith("1"):
                stage = "1. Not Found"
            elif stage.startswith("2"):
                stage = "2. Not Passed"
            elif stage.startswith("3"):
                stage = "3. LLM Error"
            elif stage == "parse_error":
                stage = "Parse Error"
            error_stages[stage] = error_stages.get(stage, 0) + 1

    if error_stages:
        plt.figure(figsize=(8, 6))
        stages = list(error_stages.keys())
        counts = list(error_stages.values())
        sorted_indices = np.argsort(counts)
        stages = [stages[i] for i in sorted_indices]
        counts = [counts[i] for i in sorted_indices]

        bars = plt.barh(stages, counts, color='#e67e22')
        plt.title("Error Stage Attribution (API)")
        plt.xlabel("Number of Errors")
        for bar in bars:
            plt.text(bar.get_width() + 0.1, bar.get_y() + bar.get_height() / 2, f'{int(bar.get_width())}', va='center')
        plt.tight_layout()
        plt.savefig(os.path.join(RESULTS_DIR, "plot4_error_attribution_api.png"), dpi=300)
        plt.close()

    print(f"\n✅ API 版图表已生成并保存至 {RESULTS_DIR} 目录！")


if __name__ == "__main__":
    plot_all()