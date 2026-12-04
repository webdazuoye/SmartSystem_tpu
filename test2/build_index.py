# ==========================================
# 脚本：build_index.py
# 作用：加载语料库，将文章转为向量，并保存供检索使用
# ==========================================
import json
import os
import numpy as np
from sentence_transformers import SentenceTransformer
from tqdm import tqdm
from config import DATA_DIR, VECTOR_DIR, ENCODER_NAME


def build_index():
    corpus_path = os.path.join(DATA_DIR, "corpus.jsonl")
    if not os.path.exists(corpus_path):
        print(f"❌ 找不到 {corpus_path}，请检查数据路径！")
        return

    print(f"1. 正在加载语料库: {corpus_path}")
    corpus = []
    with open(corpus_path, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                corpus.append(json.loads(line))

    print(f"   共加载 {len(corpus)} 篇文档。")

    # 准备要编码的文本
    # 规则：title + "\n" + 把 abstract（是一个列表）用空格连起来
    texts = []
    doc_ids = []
    for doc in corpus:
        # 注意：有些 abstract 可能是空的，这里做个容错
        abstract_text = " ".join(doc.get("abstract", []))
        text = doc.get("title", "") + "\n" + abstract_text
        texts.append(text)
        doc_ids.append(doc["doc_id"])

    print(f"2. 正在加载编码器模型: {ENCODER_NAME} (这可能需要几十秒...)")
    # 由于我们要算余弦相似度，直接用 Normalize 后的向量做点积最快
    model = SentenceTransformer(ENCODER_NAME)

    print(f"3. 开始将 {len(texts)} 篇文章转为向量...")
    # show_progress_bar=True 会在终端显示进度条
    # normalize_embeddings=True 表示将向量长度缩放为 1，方便后续算余弦相似度
    embeddings = model.encode(
        texts,
        batch_size=32,
        show_progress_bar=True,
        normalize_embeddings=True
    )

    # 统计截断情况（根据模型最大长度）
    max_seq_length = model.max_seq_length
    print(f"\n   ✅ 编码完成！模型最大输入长度: {max_seq_length} tokens")

    # 4. 保存矩阵和 doc_id 映射
    vector_path = os.path.join(VECTOR_DIR, "corpus_embeddings.npy")
    id_path = os.path.join(VECTOR_DIR, "doc_ids.json")

    # 保存为 .npy 格式，方便 numpy 快速读取
    np.save(vector_path, embeddings)

    with open(id_path, "w", encoding="utf-8") as f:
        json.dump(doc_ids, f, indent=2)

    print(f"💾 向量矩阵已保存至: {vector_path} (形状: {embeddings.shape})")
    print(f"💾 doc_id 映射已保存至: {id_path}")


if __name__ == "__main__":
    build_index()