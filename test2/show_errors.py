# ==========================================
# 脚本：show_errors.py
# 作用：从实验结果中自动提取四种典型错误案例，方便写报告
# ==========================================
import os
import json
from config import RESULTS_DIR, DATA_DIR
from data_utils import load_jsonl, claim_label


def show_errors():
    result_path = os.path.join(RESULTS_DIR, "exp1_results.json")
    if not os.path.exists(result_path):
        print("❌ 实验结果还没生成！")
        return

    claims_path = os.path.join(DATA_DIR, "claims_dev.jsonl")
    claims = load_jsonl(claims_path)
    id_to_gold = {c["id"]: claim_label(c) for c in claims if claim_label(c)}

    with open(result_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    main_results = data["main"]

    cases = {
        "1_Not_Found": None,
        "2_Not_Passed": None,
        "3_LLM_Error": None,
        "4_NOINFO_Error": None
    }

    for item in main_results:
        eval_rag = item["mode_rag"]["eval"]
        gold = id_to_gold.get(item["claim_id"])

        if not eval_rag["is_correct_label"]:
            stage = eval_rag.get("error_stage", "")

            if stage.startswith("1") and not cases["1_Not_Found"]:
                cases["1_Not_Found"] = item
            elif stage.startswith("2") and not cases["2_Not_Passed"]:
                cases["2_Not_Passed"] = item
            elif stage.startswith("3") and not cases["3_LLM_Error"]:
                cases["3_LLM_Error"] = item
            elif gold == "NOINFO" and not cases["4_NOINFO_Error"]:
                cases["4_NOINFO_Error"] = item

        if all(cases.values()):
            break

    for name, item in cases.items():
        print("\n" + "=" * 60)
        if not item:
            print(f"⚠️ 没有找到类型：{name} 的案例。")
            continue

        print(f"🔍 案例类型: {name}")
        print(f"断言 ID: {item['claim_id']}")
        print(f"断言内容: {item['claim']}")

        rag = item["mode_rag"]
        print(f"\n🎯 标准答案: {id_to_gold.get(item['claim_id'])}")
        print(f"🤖 模型答案: {rag['eval'].get('pred_label')}")

        print("\n📄 传入模型的文档及句子 (passed_docs):")
        for d in rag["passed_docs"]:
            print(f"  - Doc {d['doc_id']} Sentences: {d['sentences']}")

        print(f"\n📝 模型原始输出: {rag['raw']['raw_response']}")
        print(f"错误归因: {rag['eval'].get('error_stage')}")
        print("=" * 60)


if __name__ == "__main__":
    show_errors()