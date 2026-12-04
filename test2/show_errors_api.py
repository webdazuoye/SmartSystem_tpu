# ==========================================
# 脚本：show_errors_api.py
# 作用：从 API 跑出的结果中提取四种典型错误案例
# ==========================================
import os
import json
from config import RESULTS_DIR, DATA_DIR
from data_utils import load_jsonl, claim_label


def show_errors():
    result_path = os.path.join(RESULTS_DIR, "exp1_results_api.json")
    if not os.path.exists(result_path):
        print("❌ 找不到 API 结果！")
        return

    claims = load_jsonl(os.path.join(DATA_DIR, "claims_dev.jsonl"))
    id_to_gold = {c["id"]: claim_label(c) for c in claims if claim_label(c)}

    with open(result_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    main_results = data["main"]

    cases = {
        "1_Not_Found": None,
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
        print(f"📄 模型引用文档: {rag['raw']['parsed_json'].get('doc_id') if rag['raw']['parsed_json'] else 'None'}")

        print("\n📝 模型原始输出:")
        print(rag['raw']['raw_response'])
        print(f"\n错误归因: {rag['eval'].get('error_stage')}")
        print("=" * 60)


if __name__ == "__main__":
    show_errors()