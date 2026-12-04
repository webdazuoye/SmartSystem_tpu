# ==========================================
# 脚本：run_experiment_2_api.py
# 作用：比较不同 k 值 (API版)
# ==========================================
import os
import json
from tqdm import tqdm
from config import DATA_DIR, RESULTS_DIR
from retrieval import Retriever, calculate_retrieval_metrics
from context_builder import ContextBuilder
from llm_client_api import call_llm  # 👈 注意这里
from evaluate import evaluate_response
from data_utils import load_jsonl


def run_experiment_2():
    print("🚀 开始实验 2 (API版)")
    claims = load_jsonl(os.path.join(DATA_DIR, "claims_dev.jsonl"))
    with open(os.path.join(DATA_DIR, "dev_ids.json"), "r") as f:
        dev_ids = set(json.load(f))

    q_plus_claims = [c for c in claims if c["id"] in dev_ids and c["evidence"]]
    retriever = Retriever()
    builder = ContextBuilder()

    # 检索指标计算略（直接复用 run_experiment_2 里的打印逻辑即可，这里省略以保持代码简短）
    # ... (如果你需要打印检索表格，直接运行原版 run_experiment_2 即可，指标是一样的)

    print("\n🤖 正在跑 RAG k=1 和 k=5...")
    dev_claims = [c for c in claims if c["id"] in dev_ids]
    results = {"k=1": [], "k=5": []}

    for claim in tqdm(dev_claims, desc="RAG k=1 & k=5"):
        for k_str in ["k=1", "k=5"]:
            k = int(k_str.split("=")[1])
            retrieved = retriever.search(claim["claim"], k=k)
            rag_output = builder.build_rag_prompt(claim["claim"], retrieved)
            res = call_llm(rag_output["prompt"])

            eval_res = evaluate_response(claim, res["parsed_json"], rag_output["passed_docs"], mode="RAG")
            results[k_str].append({"claim_id": claim["id"], "raw": res, "eval": eval_res})

    with open(os.path.join(RESULTS_DIR, "exp2_results_api.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print("\n✅ 实验 2 完成！")


if __name__ == "__main__":
    run_experiment_2()