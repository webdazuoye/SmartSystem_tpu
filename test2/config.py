# ==========================================
# 脚本：config.py
# 作用：全局配置管理
# ==========================================
import os

# 基础路径配置
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
VECTOR_DIR = os.path.join(BASE_DIR, "vectors")
RESULTS_DIR = os.path.join(BASE_DIR, "results")

# 确保所需的文件夹存在（如果不存在会自动创建）
for d in [DATA_DIR, VECTOR_DIR, RESULTS_DIR]:
    os.makedirs(d, exist_ok=True)

# --- 模型与索引配置 ---
# 选用的编码器：BGE-small 对长文本友好（支持512 token），截断率低
ENCODER_NAME = "BAAI/bge-small-en-v1.5"
# 向量维度，BGE-small 是 384
VECTOR_DIM = 384

# --- 上下文与生成配置 ---
# 预算：输入给模型的 prompt 最大 2048 token
TOKEN_BUDGET = 2048
# 生成答案时最多允许 128 个输出 token
MAX_NEW_TOKENS = 128