# ==========================================
# 脚本：plot_results.py
# 作用：读取实验数据，一键生成 4 张专业图表
# ==========================================
import os
import json
import matplotlib.pyplot as plt
import numpy as np
from config import RESULTS_DIR, DATA_DIR
from data_utils import load_jsonl, claim_label
from retrieval import Retriever, calculate_retrieval_metrics

# 设置全局字体大小和风格
plt.rcParams.update({'font.size': 12, 'axes.titlesize': 14, 'axes.labelsize': 12})
plt.style.use('seaborn-v0_8-whitegrid')  # 使用好看的网格风格


def load_data():
    """加载所需的所有数据"""
    claims = load_jsonl(os.path.join(DATA_DIR, "claims_dev.jsonl"))
    id_to_gold = {c["id"]: claim_label(c) for c in claims if claim_label(c)}

    with open(os.path.join(RESULTS_DIR, "exp1_results.json"), "r") as f:
        exp1 = json.load(f)
    with open(os.path.join(RESULTS_DIR, "exp2_results.json"), "r") as f:
        exp2 = json.load(f)

    return claims, id_to_gold, exp1, exp2


def calc_acc(results_list, id_to_gold):
    """计算准确率"""
    correct = 0
    total = len(results_list)
    if total == 0: return 0
    for item in results_list:
        # 兼容不同的数据结构
        eval_data = item["eval"] if "eval" in item else item["mode_rag"]["eval"]
        if eval_data["is_correct_label"]:
            correct += 1
    return correct / total


def plot_all():
    claims, id_to_gold, exp1_data, exp2_data = load_data()

    # 提取需要的列表
    dev_ids = set(id_to_gold.keys())
    dev_claims = [c for c in claims if c["id"] in dev_ids]
    q_plus_claims = [c for c in dev_claims if c["evidence"]]

    exp1_main = exp1_data["main"]
    exp1_oracle = exp1_data["oracle"]
    exp2_k1 = exp2_data["k=1"]
    exp2_k5 = exp2_data["k=5"]

    # ==========================================
    # 图 1：检索指标随 k 的变化 (Hit, Recall, MRR)
    # ==========================================
    print("📈 正在生成图 1：检索指标折线图...")
    retriever = Retriever()
    ks = [1, 3, 5]
    hits, recalls, mrrs = [], [], []

    for k in ks:
        h_list, r_list, rr_list = [], [], []
        for claim in q_plus_claims:
            gt_docs = list(claim["evidence"].keys())
            retrieved = retriever.search(claim["claim"], k=k)
            ret_ids = [str(r["doc_id"]) for r in retrieved]
            h, r, rr = calculate_retrieval_metrics(ret_ids, gt_docs, k)
            h_list.append(h)
            r_list.append(r)
            rr_list.append(rr)
        hits.append(np.mean(h_list))
        recalls.append(np.mean(r_list))
        mrrs.append(np.mean(rr_list))

    plt.figure(figsize=(8, 5))
    plt.plot(ks, hits, marker='o', label='Hit@k', linewidth=2)
    plt.plot(ks, recalls, marker='s', label='Recall@k', linewidth=2)
    plt.plot(ks, mrrs, marker='^', label='MRR@k', linewidth=2)
    plt.title("Retrieval Metrics vs k (Q+ Set)")
    plt.xlabel("k (Number of retrieved documents)")
    plt.ylabel("Score")
    plt.xticks(ks)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "plot1_retrieval_metrics.png"), dpi=300)
    plt.close()

    # ==========================================
    # 图 2：各模式准确率对比 (条形图)
    # ==========================================
    print("📊 正在生成图 2：准确率对比条形图...")
    acc_llm = calc_acc(exp1_main, id_to_gold)  # 注意：这里取的是 main 里的 llm_only
    # 修正一下提取 accuracy 的方式
    llm_only_correct = sum(1 for item in exp1_main if item["mode_llm_only"]["eval"]["is_correct_label"])
    acc_llm = llm_only_correct / len(exp1_main)

    acc_rag_1 = calc_acc(exp2_k1, id_to_gold)
    acc_rag_3 = calc_acc(exp1_main, id_to_gold)
    acc_rag_5 = calc_acc(exp2_k5, id_to_gold)

    oracle_correct = sum(1 for item in exp1_oracle if item["mode_oracle"]["eval"]["is_correct_label"])
    acc_oracle = oracle_correct / len(exp1_oracle)

    modes = ['LLM-only', 'RAG (k=1)', 'RAG (k=3)', 'RAG (k=5)', 'Oracle']
    accs = [acc_llm, acc_rag_1, acc_rag_3, acc_rag_5, acc_oracle]
    colors = ['#95a5a6', '#3498db', '#3498db', '#3498db', '#e74c3c']

    plt.figure(figsize=(10, 5))
    bars = plt.bar(modes, accs, color=colors)
    plt.title("Accuracy Comparison across Modes")
    plt.ylabel("Accuracy")
    plt.ylim(0, 1.0)

    # 在柱子上标注数值
    for bar in bars:
        yval = bar.get_height()
        plt.text(bar.get_x() + bar.get_width() / 2, yval + 0.02, f"{yval:.2%}", ha='center', va='bottom')

    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "plot2_accuracy_comparison.png"), dpi=300)
    plt.close()

    # ==========================================
    # 图 3：LLM-only 到 RAG 的转移矩阵 (饼图/柱状图)
    # ==========================================
    print("🥧 正在生成图 3：RAG 修复/搞砸转移图...")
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

    labels = ['Fixed by RAG\n(LLM Wrong -> RAG Right)', 'Broken by RAG\n(LLM Right -> RAG Wrong)', 'Both Correct',
              'Both Wrong']
    sizes = [fixed, broken, both_correct, both_wrong]
    # 如果某些值为0，为了饼图好看可以过滤掉
    colors_pie = ['#2ecc71', '#e74c3c', '#3498db', '#bdc3c7']

    # 过滤掉 0 的项
    active_labels = [l for l, s in zip(labels, sizes) if s > 0]
    active_sizes = [s for s in sizes if s > 0]
    active_colors = [c for c, s in zip(colors_pie, sizes) if s > 0]

    plt.figure(figsize=(8, 8))
    plt.pie(active_sizes, labels=active_labels, colors=active_colors, autopct='%1.1f%%', startangle=140,
            wedgeprops={'edgecolor': 'white'})
    plt.title("Impact of RAG on LLM Predictions (n=90)")
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "plot3_transition.png"), dpi=300)
    plt.close()

    # ==========================================
    # 图 4：错误归因分布 (在 RAG 答错的案例中)
    # ==========================================
    print("🥧 正在生成图 4：错误归因分布图...")
    error_stages = {}
    for item in exp1_main:
        eval_rag = item["mode_rag"]["eval"]
        if not eval_rag["is_correct_label"]:
            stage = eval_rag.get("error_stage", "Unknown")
            # 简化标签
            if stage.startswith("1"): stage = "1. Not Found"
            elif stage.startswith("2"): stage = "2. Not Passed"
            elif stage.startswith("3"): stage = "3. LLM Error"
            elif stage == "parse_error": stage = "Parse Error"
            error_stages[stage] = error_stages.get(stage, 0) + 1

    if error_stages:
        plt.figure(figsize=(8, 6))
        # 用水平条形图更好看
        stages = list(error_stages.keys())
        counts = list(error_stages.values())

        # 按数量排序
        sorted_indices = np.argsort(counts)
        stages = [stages[i] for i in sorted_indices]
        counts = [counts[i] for i in sorted_indices]

        bars = plt.barh(stages, counts, color='#e67e22')
        plt.title("Error Stage Attribution for RAG Failures")
        plt.xlabel("Number of Errors")
        for bar in bars:
            width = bar.get_width()
            plt.text(width + 0.1, bar.get_y() + bar.get_height() / 2, f'{int(width)}', va='center')
        plt.tight_layout()
        plt.savefig(os.path.join(RESULTS_DIR, "plot4_error_attribution.png"), dpi=300)
        plt.close()
    else:
        print("  (RAG 没有任何错误，跳过图 4)")

    print(f"\n✅ 所有图表已生成并保存至 {RESULTS_DIR} 目录！")


if __name__ == "__main__":
    plot_all()