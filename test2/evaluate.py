# ==========================================
# 脚本：evaluate.py
# 作用：评估模型回答的正确性、引用准确性，并提取错误案例
# ==========================================
def evaluate_response(claim, parsed_json, passed_docs, mode="RAG"):
    """
    评估单条回答。
    :param claim: 原始断言数据（包含标准答案 evidence）
    :param parsed_json: 模型解析出的字典 {"label": ..., "doc_id": ..., "sentences": ...}
    :param passed_docs: 实际传给模型的文档和句子列表 [{"doc_id": "123", "sentences": [0,1]}, ...]
    :param mode: 模式 (LLM-only / RAG / Oracle)
    """
    # 1. 确定标准答案
    # 如果 evidence 为空，则是 NOINFO
    gold_label = "NOINFO"
    gold_docs = []
    if claim["evidence"]:
        # 拿第一个证据的标签作为整条数据的标准标签
        first_ev = list(claim["evidence"].values())[0][0]
        gold_label = first_ev["label"]
        gold_docs = list(claim["evidence"].keys())

    # 2. 基础校验与打分
    if not parsed_json:
        # 解析失败的，全算错，但必须保留 gold_label 供后续统计
        return {
            "is_correct_label": False,
            "is_valid_citation": False,
            "error_stage": "parse_error",
            "gold_label": gold_label,  # 👈 加上这一行
            "pred_label": None         # 👈 加上这一行
        }

    pred_label = parsed_json.get("label")
    pred_doc_id = str(parsed_json.get("doc_id")) if parsed_json.get("doc_id") else None
    pred_sentences = parsed_json.get("sentences", [])

    # 计算标签是否正确
    is_correct_label = (pred_label == gold_label)

    # 3. 验证引用有效性（不能瞎编）
    is_valid_citation = False
    if pred_label in ("SUPPORT", "CONTRADICT"):
        # 模型给出的 doc_id 必须在实际传给它的文档里
        passed_doc_ids = [str(d["doc_id"]) for d in passed_docs]
        if pred_doc_id in passed_doc_ids:
            # 模型给出的句子编号，必须在实际传入的句子列表里
            for d in passed_docs:
                if str(d["doc_id"]) == pred_doc_id:
                    valid_sents = d["sentences"]
                    if all(s in valid_sents for s in pred_sentences) and len(pred_sentences) > 0:
                        is_valid_citation = True

    # 4. 错误阶段归因（用于实验 4.3 错误分析）
    error_stage = None
    if not is_correct_label:
        if mode == "RAG":
            # 判断是否检索到了证据（通过 passed_docs 判断）
            passed_doc_ids = [str(d["doc_id"]) for d in passed_docs]
            has_gold_doc = any(g in passed_doc_ids for g in gold_docs)

            if not has_gold_doc:
                error_stage = "1. 检索未找到 (Not Found)"
            elif has_gold_doc:
                # 检查传进去的句子是否包含标准证据句子
                contains_rationale = False
                for d in passed_docs:
                    if str(d["doc_id"]) in gold_docs:
                        gold_sents = claim["evidence"][str(d["doc_id"])][0]["sentences"]
                        if all(gs in d["sentences"] for gs in gold_sents):
                            contains_rationale = True
                            break
                if not contains_rationale:
                    error_stage = "2. 找到了但没装进预算 (Not Passed)"
                else:
                    error_stage = "3. 装进去了但模型读错 (LLM Error)"
        else:
            error_stage = "LLM Error"

    return {
        "is_correct_label": is_correct_label,
        "is_valid_citation": is_valid_citation,
        "error_stage": error_stage,
        "gold_label": gold_label,
        "pred_label": pred_label
    }