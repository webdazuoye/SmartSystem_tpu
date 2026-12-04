# ==========================================
# 脚本：run_experiments_api.py
# 作用：执行全量实验 1 (使用外部 API)
# ==========================================
import os
import json
import time
from tqdm import tqdm
from config import DATA_DIR, RESULTS_DIR
from retrieval import Retriever
from context_builder import ContextBuilder
from llm_client_api import call_llm  # 👈 注意这里变了
from evaluate import evaluate_response


def run_experiment_1(dev_claims, retriever, builder):
    print("🚀 开始实验 1：LLM-only vs RAG vs Oracle (API版)")
    results, oracle_results = [], []

    for claim in tqdm(dev_claims, desc="LLM-only & RAG"):
        prompt_only = f"You are a scientific fact-checking assistant. Please classify the claim: '{claim['claim']}' as SUPPORT, CONTRADICT, or NOINFO. Output JSON only."
        res_only = call_llm(prompt_only)

        retrieved = retriever.search(claim["claim"], k=3)
        rag_output = builder.build_rag_prompt(claim["claim"], retrieved)
        res_rag = call_llm(rag_output["prompt"])

        eval_only = evaluate_response(claim, res_only["parsed_json"], [], mode="LLM-only")
        eval_rag = evaluate_response(claim, res_rag["parsed_json"], rag_output["passed_docs"], mode="RAG")

        results.append({
            "claim_id": claim["id"], "claim": claim["claim"],
            "mode_llm_only": {"raw": res_only, "eval": eval_only},
            "mode_rag": {"raw": res_rag, "eval": eval_rag, "retrieved": retrieved,
                         "passed_docs": rag_output["passed_docs"], "prompt_tokens": rag_output["prompt_tokens"]}
        })

        if claim["evidence"]:
            gold_doc_id = list(claim["evidence"].keys())[0]
            oracle_retrieved = [{"doc_id": gold_doc_id, "score": 1.0}]
            oracle_output = builder.build_rag_prompt(claim["claim"], oracle_retrieved)
            res_oracle = call_llm(oracle_output["prompt"])
            eval_oracle = evaluate_response(claim, res_oracle["parsed_json"], oracle_output["passed_docs"],
                                            mode="Oracle")
            oracle_results.append({"claim_id": claim["id"], "mode_oracle": {"raw": res_oracle, "eval": eval_oracle,
                                                                            "passed_docs": oracle_output[
                                                                                "passed_docs"]}})

    save_path = os.path.join(RESULTS_DIR, "exp1_results_api.json")  # 👈 存为新文件
    with open(save_path, "w", encoding="utf-8") as f:
        json.dump({"main": results, "oracle": oracle_results}, f, indent=2)
    print(f"\n✅ 实验 1 完成！结果已保存至 {save_path}")


if __name__ == "__main__":
    with open(os.path.join(DATA_DIR, "claims_dev.jsonl"), "r", encoding="utf-8") as f:
        claims = [json.loads(line) for line in f]
    with open(os.path.join(DATA_DIR, "dev_ids.json"), "r") as f:
        dev_ids = set(json.load(f))
    dev_claims = [c for c in claims if c["id"] in dev_ids]

    run_experiment_1(dev_claims, Retriever(), ContextBuilder())