# ==========================================
# 脚本：analyze_results.py
# 作用：读取实验结果，计算 Accuracy，并生成 Markdown 表格
# ==========================================
import os
import json
from config import RESULTS_DIR, DATA_DIR
from data_utils import load_jsonl, claim_label


def analyze():
    result_path = os.path.join(RESULTS_DIR, "exp1_results.json")
    if not os.path.exists(result_path):
        print("❌ 找不到 exp1_results.json，请确保实验跑完了！")
        return

    # 1. 加载原始数据，获取绝对准确的标准标签
    claims_path = os.path.join(DATA_DIR, "claims_dev.jsonl")
    claims = load_jsonl(claims_path)
    # 生成一个映射表：id -> gold_label
    id_to_gold = {c["id"]: claim_label(c) for c in claims if claim_label(c)}

    # 2. 读取旧的结果文件
    with open(result_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    main_results = data["main"]
    oracle_results = data["oracle"]

    # --- 统计实验 1：LLM-only vs RAG ---
    stats = {
        "llm_only": {"total": 0, "correct": 0, "class_correct": {"SUPPORT": 0, "CONTRADICT": 0, "NOINFO": 0},
                     "class_total": {"SUPPORT": 0, "CONTRADICT": 0, "NOINFO": 0}},
        "rag": {"total": 0, "correct": 0, "valid_citation": 0,
                "class_correct": {"SUPPORT": 0, "CONTRADICT": 0, "NOINFO": 0},
                "class_total": {"SUPPORT": 0, "CONTRADICT": 0, "NOINFO": 0}}
    }

    transitions = {"llm_to_rag_fixed": 0, "llm_to_rag_broken": 0, "both_correct": 0, "both_wrong": 0}

    for item in main_results:
        eval_only = item["mode_llm_only"]["eval"]
        eval_rag = item["mode_rag"]["eval"]

        # 👇 关键修改：直接从映射表取标准答案
        gold = id_to_gold.get(item["claim_id"])
        if not gold:
            continue

            # 统计 LLM-only
        stats["llm_only"]["total"] += 1
        stats["llm_only"]["class_total"][gold] += 1
        if eval_only["is_correct_label"]:
            stats["llm_only"]["correct"] += 1
            stats["llm_only"]["class_correct"][gold] += 1

        # 统计 RAG
        stats["rag"]["total"] += 1
        stats["rag"]["class_total"][gold] += 1
        if eval_rag["is_correct_label"]:
            stats["rag"]["correct"] += 1
            stats["rag"]["class_correct"][gold] += 1
        if eval_rag.get("is_valid_citation"):
            stats["rag"]["valid_citation"] += 1

        # 统计转移
        if not eval_only["is_correct_label"] and eval_rag["is_correct_label"]:
            transitions["llm_to_rag_fixed"] += 1
        elif eval_only["is_correct_label"] and not eval_rag["is_correct_label"]:
            transitions["llm_to_rag_broken"] += 1
        elif eval_only["is_correct_label"] and eval_rag["is_correct_label"]:
            transitions["both_correct"] += 1
        else:
            transitions["both_wrong"] += 1

    # --- 统计 Oracle ---
    oracle_total = len(oracle_results)
    oracle_correct = sum(1 for item in oracle_results if item["mode_oracle"]["eval"]["is_correct_label"])

    # --- 打印报告表格 ---
    print("### 实验 1 表格：LLM-only vs RAG\n")
    print("| 模式 | Accuracy | SUPPORT Recall | CONTRADICT Recall | NOINFO Recall | 有效引用率 |")
    print("| :--- | :--- | :--- | :--- | :--- | :--- |")

    for mode_name, mode_key in [("LLM-only", "llm_only"), ("RAG (k=3)", "rag")]:
        s = stats[mode_key]
        acc = s["correct"] / s["total"] if s["total"] > 0 else 0
        rec_sup = s["class_correct"]["SUPPORT"] / s["class_total"]["SUPPORT"] if s["class_total"]["SUPPORT"] > 0 else 0
        rec_con = s["class_correct"]["CONTRADICT"] / s["class_total"]["CONTRADICT"] if s["class_total"][
                                                                                           "CONTRADICT"] > 0 else 0
        rec_noi = s["class_correct"]["NOINFO"] / s["class_total"]["NOINFO"] if s["class_total"]["NOINFO"] > 0 else 0

        cit_str = f"{s['valid_citation'] / s['total']:.2%}" if mode_key == "rag" and s['total'] > 0 else "-"

        print(f"| {mode_name} | {acc:.2%} | {rec_sup:.2%} | {rec_con:.2%} | {rec_noi:.2%} | {cit_str} |")

    if oracle_total > 0:
        print(
            f"\n**Oracle 准确率 (仅限 60 条有证据断言)**: {oracle_correct / oracle_total:.2%} ({oracle_correct}/{oracle_total})\n")

    print("### 实验 1 表格：LLM-only 到 RAG 的转移矩阵\n")
    print("| 状态 | 数量 | 占比 |")
    print("| :--- | :--- | :--- |")
    print(
        f"| LLM 错 -> RAG 对 (被修复) | {transitions['llm_to_rag_fixed']} | {transitions['llm_to_rag_fixed'] / 90:.2%} |")
    print(
        f"| LLM 对 -> RAG 错 (被搞砸) | {transitions['llm_to_rag_broken']} | {transitions['llm_to_rag_broken'] / 90:.2%} |")
    print(f"| 两者都对 | {transitions['both_correct']} | {transitions['both_correct'] / 90:.2%} |")
    print(f"| 两者都错 | {transitions['both_wrong']} | {transitions['both_wrong'] / 90:.2%} |")


if __name__ == "__main__":
    analyze()