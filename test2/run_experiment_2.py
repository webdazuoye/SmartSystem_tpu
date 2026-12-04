# ==========================================
# 脚本：run_experiment_2.py
# 作用：计算不同 k 值下的检索指标，并生成 k=1 和 k=5 的 RAG 结果
# ==========================================
import os
import json
import time
from tqdm import tqdm
from config import DATA_DIR, RESULTS_DIR
from retrieval import Retriever, calculate_retrieval_metrics
from context_builder import ContextBuilder
from llm_client import call_llm
from data_utils import load_jsonl, claim_label


def run_experiment_2():
    print("🚀 开始实验 2：比较不同 k 值")

    # 1. 加载数据，筛选出有证据的 60 条（Q+）
    claims = load_jsonl(os.path.join(DATA_DIR, "claims_dev.jsonl"))
    with open(os.path.join(DATA_DIR, "dev_ids.json"), "r") as f:
        dev_ids = set(json.load(f))

    q_plus_claims = []
    for c in claims:
        if c["id"] in dev_ids and c["evidence"]:
            q_plus_claims.append(c)

    print(f"📊 Q+ 集合大小: {len(q_plus_claims)} 条")

    retriever = Retriever()
    builder = ContextBuilder()

    # ---------------------------------------------------------
    # 第一部分：纯检索指标计算 (Hit@k, Recall@k, MRR@k)
    # ---------------------------------------------------------
    print("\n📈 正在计算检索指标...")
    k_values = [1, 3, 5]
    retrieval_metrics = {k: {"hit": [], "recall": [], "rr": [], "passed_rationale": 0} for k in k_values}

    for claim in tqdm(q_plus_claims, desc="计算指标"):
        ground_truth_docs = list(claim["evidence"].keys())
        retrieved = retriever.search(claim["claim"], k=5)
        retrieved_ids = [str(r["doc_id"]) for r in retrieved]

        # 使用组装器看看实际塞进去了多少（不需要大模型）
        rag_output = builder.build_rag_prompt(claim["claim"], retrieved)
        passed_docs = rag_output["passed_docs"]

        # 检查黄金证据是否被完整传入
        contains_rationale = False
        for d in passed_docs:
            if str(d["doc_id"]) in ground_truth_docs:
                gold_sents = claim["evidence"][str(d["doc_id"])][0]["sentences"]
                if all(gs in d["sentences"] for gs in gold_sents):
                    contains_rationale = True
                    break

        for k in k_values:
            hit, recall, rr = calculate_retrieval_metrics(retrieved_ids, ground_truth_docs, k)
            retrieval_metrics[k]["hit"].append(hit)
            retrieval_metrics[k]["recall"].append(recall)
            retrieval_metrics[k]["rr"].append(rr)

            if k == 3 and contains_rationale:  # 记录 k=3 时的传入比例
                retrieval_metrics[k]["passed_rationale"] += 1

    # 打印结果表格
    print("\n### 实验 2 表格：检索指标")
    print("| k | Hit@k | Recall@k | MRR@k | 传入证据比例 (k=3) |")
    print("| :--- | :--- | :--- | :--- | :--- |")
    for k in k_values:
        m = retrieval_metrics[k]
        hit_mean = sum(m["hit"]) / len(m["hit"])
        rec_mean = sum(m["recall"]) / len(m["recall"])
        mrr_mean = sum(m["rr"]) / len(m["rr"])
        pr_str = f"{m['passed_rationale'] / len(q_plus_claims):.2%}" if k == 3 else "-"
        print(f"| {k} | {hit_mean:.4f} | {rec_mean:.4f} | {mrr_mean:.4f} | {pr_str} |")

    # ---------------------------------------------------------
    # 第二部分：模型调用 (k=1 和 k=5)
    # ---------------------------------------------------------
    print("\n🤖 正在跑 RAG k=1 和 k=5 (只跑 90 条 dev)...")
    dev_claims = [c for c in claims if c["id"] in dev_ids]
    results = {"k=1": [], "k=5": []}

    for claim in tqdm(dev_claims, desc="RAG k=1 & k=5"):
        for k_str in ["k=1", "k=5"]:
            k = int(k_str.split("=")[1])
            retrieved = retriever.search(claim["claim"], k=k)
            rag_output = builder.build_rag_prompt(claim["claim"], retrieved)
            res = call_llm(rag_output["prompt"])

            # 借用 evaluate 的打分逻辑
            from evaluate import evaluate_response
            eval_res = evaluate_response(claim, res["parsed_json"], rag_output["passed_docs"], mode="RAG")

            results[k_str].append({
                "claim_id": claim["id"],
                "raw": res,
                "eval": eval_res
            })

    with open(os.path.join(RESULTS_DIR, "exp2_results.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print("\n✅ 实验 2 完成！结果已保存至 results/exp2_results.json")


if __name__ == "__main__":
    run_experiment_2()