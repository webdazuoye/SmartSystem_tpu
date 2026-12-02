import os

os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
os.environ["HUGGINGFACE_HUB_ENDPOINT"] = "https://hf-mirror.com"

from transformers import AutoTokenizer
import uuid

# ==========================================
# 【新增】动态获取 data 目录的绝对路径
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))  # 获取 client 文件夹路径
BASE_DIR = os.path.dirname(CURRENT_DIR)  # 获取 test1 文件夹路径
DATA_FILE = os.path.join(BASE_DIR, "data", "pride_and_prejudice.txt")
# ==========================================

tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-3B-Instruct")


# 【修改】函数里不需要传文件路径了，直接用前面算好的 DATA_FILE
def get_text_by_tokens(target_length):
    """读取文本并按目标 token 长度截断"""
    with open(DATA_FILE, "r", encoding="utf-8") as f:
        text = f.read()

    start_idx = text.find("Chapter 1")
    if start_idx != -1:
        text = text[start_idx:]

    tokens = tokenizer.encode(text)

    if len(tokens) < target_length:
        raise ValueError(f"文本太短，无法截取 {target_length} 个 token。")

    return tokenizer.decode(tokens[:target_length])


def build_prompt(target_length):
    """构造带唯一标签的 Prompt，防止 Ollama 复用前缀缓存"""
    text = get_text_by_tokens(target_length)  # 这里去掉了文件路径参数
    unique_id = str(uuid.uuid4())
    prompt = f"ID:{unique_id}\nSummarize the following text in one sentence.\n\n{text}"
    return prompt