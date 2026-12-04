# ==========================================
# 脚本：run_experiments.py
# 作用：串联所有模块，执行全量实验并保存结果
# ==========================================
import os
import json
import time
from tqdm import tqdm

from config import DATA_DIR, RESULTS_DIR
from retrieval import Retriever
from context_builder import ContextBuilder
from llm_client import call_llm
from evaluate import evaluate_response


def run_experiment_1(dev_claims, retriever, builder):
    """实验 1：LLM-only vs RAG(k=3) vs Oracle"""
    print("\n" + "=" * 50)
    print("🚀 开始实验 1：LLM-only vs RAG vs Oracle")
    print("=" * 50)

    results = []
    oracle_results = []

    # 1. 跑 LLM-only 和 RAG
    for claim in tqdm(dev_claims, desc="LLM-only & RAG"):
        # 模式 A: LLM-only (不给检索文档)
        prompt_only = f"You are a scientific fact-checking assistant. Please classify the claim: '{claim['claim']}' as SUPPORT, CONTRADICT, or NOINFO. Output JSON only."
        res_only = call_llm(prompt_only)

        # 模式 B: RAG (k=3)
        retrieved = retriever.search(claim["claim"], k=3)
        rag_output = builder.build_rag_prompt(claim["claim"], retrieved)
        res_rag = call_llm(rag_output["prompt"])

        # 评估
        eval_only = evaluate_response(claim, res_only["parsed_json"], [], mode="LLM-only")
        eval_rag = evaluate_response(claim, res_rag["parsed_json"], rag_output["passed_docs"], mode="RAG")

        results.append({
            "claim_id": claim["id"],
            "claim": claim["claim"],
            "mode_llm_only": {"raw": res_only, "eval": eval_only},
            "mode_rag": {
                "raw": res_rag,
                "eval": eval_rag,
                "retrieved": retrieved,
                "passed_docs": rag_output["passed_docs"],
                "prompt_tokens": rag_output["prompt_tokens"]
            }
        })

        # 2. 顺手把 Oracle 跑了 (只对有证据的 SUPPORT/CONTRADICT)
        if claim["evidence"]:
            # 构造标准答案的检索列表，强制得分 1.0，排名第 1
            gold_doc_id = list(claim["evidence"].keys())[0]
            oracle_retrieved = [{"doc_id": gold_doc_id, "score": 1.0}]

            # 用组装器生成 Oracle Prompt
            oracle_output = builder.build_rag_prompt(claim["claim"], oracle_retrieved)
            res_oracle = call_llm(oracle_output["prompt"])

            eval_oracle = evaluate_response(claim, res_oracle["parsed_json"], oracle_output["passed_docs"],
                                            mode="Oracle")

            oracle_results.append({
                "claim_id": claim["id"],
                "mode_oracle": {
                    "raw": res_oracle,
                    "eval": eval_oracle,
                    "passed_docs": oracle_output["passed_docs"]
                }
            })

    # 保存结果
    save_path = os.path.join(RESULTS_DIR, "exp1_results.json")
    with open(save_path, "w", encoding="utf-8") as f:
        json.dump({"main": results, "oracle": oracle_results}, f, indent=2)

    print(f"\n✅ 实验 1 完成！结果已保存至 results/exp1_results.json")
    return results, oracle_results


if __name__ == "__main__":
    # 加载 dev 数据
    with open(os.path.join(DATA_DIR, "claims_dev.jsonl"), "r", encoding="utf-8") as f:
        claims = [json.loads(line) for line in f]
    with open(os.path.join(DATA_DIR, "dev_ids.json"), "r") as f:
        dev_ids = set(json.load(f))
    dev_claims = [c for c in claims if c["id"] in dev_ids]

    print(f"📊 已加载 {len(dev_claims)} 条 dev 断言。")

    # 初始化组件
    retriever = Retriever()
    builder = ContextBuilder()

    # 运行实验
    start_time = time.time()
    run_experiment_1(dev_claims, retriever, builder)
    print(f"⏱️ 实验总耗时: {(time.time() - start_time) / 60:.2f} 分钟")