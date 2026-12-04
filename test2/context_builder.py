# ==========================================
# 脚本：context_builder.py
# 作用：按照 2048 Token 预算组装 Prompt，并记录哪些句子被传给了模型
# ==========================================
import os
import json
from transformers import AutoTokenizer
from config import DATA_DIR, ENCODER_NAME, TOKEN_BUDGET


class ContextBuilder:
    def __init__(self):
        print("📦 初始化上下文组装器...")
        # 加载分词器（Tokenizer），必须与模型一致才能准确算 Token
        # 注意：BGE 模型的 tokenizer 和 Llama 模型可能不同，这里用 BGE 的做近似
        # 如果模型服务端有 /tokenize 接口，最好用服务端的
        self.tokenizer = AutoTokenizer.from_pretrained(ENCODER_NAME)

        # 加载完整的语料库内容（用来提取标题和具体句子）
        self.corpus = {}
        corpus_path = os.path.join(DATA_DIR, "corpus.jsonl")
        with open(corpus_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    doc = json.loads(line)
                    # 统一用字符串存 doc_id
                    self.corpus[str(doc["doc_id"])] = doc

    def count_tokens(self, text):
        """计算一段文本的 Token 数量"""
        return len(self.tokenizer.encode(text))

    def build_rag_prompt(self, claim_text, retrieved_docs, mode="RAG"):
        """
        核心逻辑：把检索到的文档塞进 Prompt，直到达到 2048 token 上限。
        """
        # 1. 基础指令（System Prompt）
        instruction = "You are a scientific fact-checking assistant. Based solely on the provided documents, classify the claim as SUPPORT, CONTRADICT, or NOINFO. Output JSON only."

        # 2. 组装 Prompt 头部
        prompt_header = f"{instruction}\n\nClaim: {claim_text}\n\nDocuments:\n"

        current_tokens = self.count_tokens(prompt_header)

        # 记录实际传进去的文档和句子（用于实验分析）
        passed_docs_info = []  # 形如 [{"doc_id": "123", "sentences": [0, 1]}, ...]

        # 3. 按排名遍历检索结果
        for res in retrieved_docs:
            doc_id = str(res["doc_id"])
            doc = self.corpus.get(doc_id)
            if not doc:
                continue

            doc_text = f"[DOC_ID: {doc_id}] Title: {doc['title']}\n"
            sentences_in_doc = doc.get("abstract", [])

            # 尝试把整个文档标题加进去
            doc_tokens = self.count_tokens(doc_text)
            if current_tokens + doc_tokens > TOKEN_BUDGET:
                break  # 连标题都塞不下了，直接结束

            # 临时变量，记录当前文档实际塞进去了哪些句子
            current_doc_sentences = []
            doc_text_to_add = doc_text

            # 一句一句地加正文
            for idx, sent in enumerate(sentences_in_doc):
                sent_str = f"  Sentence [{idx}]: {sent}\n"
                sent_tokens = self.count_tokens(sent_str)

                # 检查预算
                if current_tokens + doc_tokens + sent_tokens <= TOKEN_BUDGET:
                    doc_text_to_add += sent_str
                    doc_tokens += sent_tokens
                    current_doc_sentences.append(idx)
                else:
                    # 预算满了，停止加这句话，整个组装过程结束
                    break

            # 把组装好的这个文档加入总 Prompt
            prompt_header += doc_text_to_add + "\n"
            current_tokens += doc_tokens
            passed_docs_info.append({
                "doc_id": doc_id,
                "sentences": current_doc_sentences
            })

            # 如果预算已经塞得很满（比如剩余不到 20 个 token），提前结束
            if current_tokens > TOKEN_BUDGET - 20:
                break

        # 4. 组装 Prompt 尾部（要求输出 JSON 的格式）
        prompt_footer = "\nPlease output your verdict in strict JSON format with keys: label, doc_id, sentences."
        full_prompt = prompt_header + prompt_footer

        # 最终确认一下 token 数（以防万一超出一点点）
        final_tokens = self.count_tokens(full_prompt)

        return {
            "prompt": full_prompt,
            "prompt_tokens": final_tokens,
            "passed_docs": passed_docs_info  # 这是一个非常重要的“三列表”中的中间表
        }


# ==========================================
# 本地测试代码
# ==========================================
if __name__ == "__main__":
    from retrieval import Retriever
    import json

    # 加载数据
    claims_path = os.path.join(DATA_DIR, "claims_dev.jsonl")
    with open(claims_path, "r", encoding="utf-8") as f:
        claims = [json.loads(line) for line in f]

    with open(os.path.join(DATA_DIR, "dev_ids.json"), "r") as f:
        dev_ids = set(json.load(f))
    dev_claims = [c for c in claims if c["id"] in dev_ids]

    # 选第一条有证据的测试
    test_claim = next(c for c in dev_claims if c["evidence"])

    print(f"\n📝 测试断言: {test_claim['claim']}")

    # 1. 先检索 (k=3)
    retriever = Retriever()
    retrieved = retriever.search(test_claim["claim"], k=3)

    # 2. 再组装
    builder = ContextBuilder()
    rag_output = builder.build_rag_prompt(test_claim["claim"], retrieved)

    print(f"\n📊 组装结果:")
    print(f"  实际消耗 Token: {rag_output['prompt_tokens']} / {TOKEN_BUDGET}")
    print(f"  实际传入文档数: {len(rag_output['passed_docs'])}")

    print(f"\n📄 传入的文档及句子:")
    for d in rag_output["passed_docs"]:
        print(f"  - Doc {d['doc_id']}: 传入了句子 {d['sentences']}")

    print("\n" + "=" * 50)
    print("【完整 Prompt 预览】:")
    print("=" * 50)
    print(rag_output['prompt'])