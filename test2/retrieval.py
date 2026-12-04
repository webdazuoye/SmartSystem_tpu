# ==========================================
# 脚本：retrieval.py
# 作用：加载预计算的向量，实现余弦相似度检索，并计算检索评估指标（Hit, Recall, MRR）
# ==========================================
import os
import json
import numpy as np
from sentence_transformers import SentenceTransformer
from config import VECTOR_DIR, ENCODER_NAME, DATA_DIR


class Retriever:
    def __init__(self):
        print("🔍 初始化检索器，加载向量和模型...")
        # 1. 加载向量矩阵 (5183, 384)
        self.embeddings = np.load(os.path.join(VECTOR_DIR, "corpus_embeddings.npy"))

        # 2. 加载 doc_id 映射列表
        with open(os.path.join(VECTOR_DIR, "doc_ids.json"), "r", encoding="utf-8") as f:
            self.doc_ids = json.load(f)

        # 3. 加载编码器模型（用于把 claim 变成向量）
        # 注意：这里加载模型会有几秒钟延迟
        self.model = SentenceTransformer(ENCODER_NAME)

    def search(self, query_text, k=3):
        """
        给定一个查询（断言文本），返回前 k 个最相似的文档及其得分。
        """
        # 1. 把断言转为向量，并归一化（长度变为1）
        # 归一化后，两个向量的点积就等于它们的余弦相似度
        query_vector = self.model.encode(query_text, normalize_embeddings=True)

        # 2. 计算点积（矩阵乘法）：(5183, 384) x (384,) -> (5183,)
        scores = np.dot(self.embeddings, query_vector)

        # 3. 获取分数最高的前 k 个索引
        # np.argsort 默认升序，取 [-k:] 再反转 [::-1] 就是降序的前 k 个
        top_k_indices = np.argsort(scores)[::-1][:k]

        # 4. 组装结果
        results = []
        for idx in top_k_indices:
            doc_id = self.doc_ids[idx]
            score = float(scores[idx])
            results.append({"doc_id": doc_id, "score": score})

        return results


# ==========================================
# 评估指标计算函数
# ==========================================
def calculate_retrieval_metrics(retrieved_doc_ids, ground_truth_doc_ids, k):
    """
    计算单条断言的 Hit@k, Recall@k, RR@k
    :param retrieved_doc_ids: 检索出来的前 k 个 doc_id 列表
    :param ground_truth_doc_ids: 标准答案中的 doc_id 列表
    :param k: 截断位置
    """
    # 我们只关心前 k 个检索结果
    top_k_retrieved = retrieved_doc_ids[:k]

    # 转为集合方便算交集
    # 统一转为字符串，防止因为 int 和 str 类型不同导致匹配失败
    rel_set = set(str(x) for x in ground_truth_doc_ids)
    ret_set = set(str(x) for x in top_k_retrieved)

    # 1. Hit@k: 只要前 k 个里有一个对的，就是 1，否则是 0
    hit = 1.0 if len(rel_set.intersection(ret_set)) > 0 else 0.0

    # 2. Recall@k: 检索到的正确文档数 / 总正确文档数
    recall = len(rel_set.intersection(ret_set)) / len(rel_set) if len(rel_set) > 0 else 0.0

    # 3. RR@k (Reciprocal Rank): 第一个正确文档排在第几名，RR 就是 1/名次
    rr = 0.0
    for rank, doc_id in enumerate(top_k_retrieved, start=1):
        if doc_id in rel_set:
            rr = 1.0 / rank
            break  # 找到第一个正确的就停止

    return hit, recall, rr


# ==========================================
# 本地测试代码（用于验证功能）
# ==========================================
if __name__ == "__main__":
    # 1. 加载 dev 的 90 条断言数据
    claims_path = os.path.join(DATA_DIR, "claims_dev.jsonl")
    with open(claims_path, "r", encoding="utf-8") as f:
        claims = [json.loads(line) for line in f]

    with open(os.path.join(DATA_DIR, "dev_ids.json"), "r") as f:
        dev_ids = set(json.load(f))

    dev_claims = [c for c in claims if c["id"] in dev_ids]

    # 初始化检索器
    retriever = Retriever()

    # 拿第一条有证据的断言测试一下
    test_claim = None
    for c in dev_claims:
        if c["evidence"]:  # 找一条有标准证据的
            test_claim = c
            break

    print("\n" + "=" * 50)
    print(f"📝 测试断言: {test_claim['claim']}")

    # 获取标准答案的 doc_id
    ground_truth_docs = list(test_claim["evidence"].keys())
    print(f"🎯 标准答案的文档 ID: {ground_truth_docs}")

    # 执行检索
    k = 3
    results = retriever.search(test_claim["claim"], k=k)
    print(f"\n🔍 检索结果前 {k} 名:")
    for i, res in enumerate(results, 1):
        is_hit = "✅ (是标准答案)" if res['doc_id'] in ground_truth_docs else ""
        print(f"  第 {i} 名: {res['doc_id']} | 相似度得分: {res['score']:.4f} {is_hit}")

    # 算指标
    retrieved_ids = [res["doc_id"] for res in results]
    hit, recall, rr = calculate_retrieval_metrics(retrieved_ids, ground_truth_docs, k)

    print(f"\n📊 指标评估 (k={k}):")
    print(f"  Hit@{k}:    {hit}")
    print(f"  Recall@{k}: {recall}")
    print(f"  RR@{k}:     {rr:.4f}")