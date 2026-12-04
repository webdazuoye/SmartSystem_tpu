# ==========================================
# 脚本：analyze_results_api.py
# 作用：分析 API 跑出的结果
# ==========================================
import os
import json
from config import RESULTS_DIR, DATA_DIR
from data_utils import load_jsonl, claim_label


def analyze():
    result_path = os.path.join(RESULTS_DIR, "exp1_results_api.json")  # 👈 读 API 结果
    claims = load_jsonl(os.path.join(DATA_DIR, "claims_dev.jsonl"))
    id_to_gold = {c["id"]: claim_label(c) for c in claims if claim_label(c)}

    with open(result_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    main_results = data["main"]
    oracle_results = data["oracle"]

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
        gold = id_to_gold.get(item["claim_id"])
        if not gold: continue

        stats["llm_only"]["total"] += 1
        stats["llm_only"]["class_total"][gold] += 1
        if eval_only["is_correct_label"]:
            stats["llm_only"]["correct"] += 1
            stats["llm_only"]["class_correct"][gold] += 1

        stats["rag"]["total"] += 1
        stats["rag"]["class_total"][gold] += 1
        if eval_rag["is_correct_label"]:
            stats["rag"]["correct"] += 1
            stats["rag"]["class_correct"][gold] += 1
        if eval_rag.get("is_valid_citation"):
            stats["rag"]["valid_citation"] += 1

        if not eval_only["is_correct_label"] and eval_rag["is_correct_label"]:
            transitions["llm_to_rag_fixed"] += 1
        elif eval_only["is_correct_label"] and not eval_rag["is_correct_label"]:
            transitions["llm_to_rag_broken"] += 1
        elif eval_only["is_correct_label"] and eval_rag["is_correct_label"]:
            transitions["both_correct"] += 1
        else:
            transitions["both_wrong"] += 1

    oracle_total = len(oracle_results)
    oracle_correct = sum(1 for item in oracle_results if item["mode_oracle"]["eval"]["is_correct_label"])

    print("### API 实验 1 表格：LLM-only vs RAG\n")
    print("| 模式 | Accuracy | SUPPORT Recall | CONTRADICT Recall | NOINFO Recall | 有效引用率 |")
    print("| :--- | :--- | :--- | :--- | :--- | :--- |")
    for mode_name, mode_key in [("LLM-only", "llm_only"), ("RAG (k=3)", "rag")]:
        s = stats[mode_key]
        acc = s["correct"] / s["total"] if s["total"] else 0
        rec_sup = s["class_correct"]["SUPPORT"] / s["class_total"]["SUPPORT"] if s["class_total"]["SUPPORT"] else 0
        rec_con = s["class_correct"]["CONTRADICT"] / s["class_total"]["CONTRADICT"] if s["class_total"][
            "CONTRADICT"] else 0
        rec_noi = s["class_correct"]["NOINFO"] / s["class_total"]["NOINFO"] if s["class_total"]["NOINFO"] else 0
        cit_str = f"{s['valid_citation'] / s['total']:.2%}" if mode_key == "rag" and s['total'] else "-"
        print(f"| {mode_name} | {acc:.2%} | {rec_sup:.2%} | {rec_con:.2%} | {rec_noi:.2%} | {cit_str} |")

    if oracle_total:
        print(f"\n**Oracle 准确率 (60 条)**: {oracle_correct / oracle_total:.2%} ({oracle_correct}/{oracle_total})\n")

    print("### API 实验 1 表格：转移矩阵\n")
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