# ==========================================
# 脚本：data_utils.py
# 作用：加载 SciFact 数据，推导标签，并按规定进行固定划分
# ==========================================
import json
import hashlib
import os


def load_jsonl(filepath):
    """
    工具函数：逐行读取 JSONL 文件。
    JSONL 文件的特点是一行就是一个独立的 JSON 对象。
    """
    data = []
    with open(filepath, 'r', encoding='utf-8') as f:
        for line in f:
            # 跳过空行
            if line.strip():
                data.append(json.loads(line))
    return data


def claim_label(claim):
    """
    解析断言（Claim）的最终标签。
    规则：
    1. 如果 evidence 为空 {}，说明语料库中没有证据，标签为 NOINFO。
    2. 如果 evidence 有内容，提取里面所有的 label。如果全是一样（比如全是 SUPPORT），返回该标签。
    3. 如果有冲突（既有 SUPPORT 又有 CONTRADICT），返回 None（实验要求排除这些）。
    """
    # 提取字典中所有的 label 存进集合（去重）
    labels = {r["label"] for rs in claim["evidence"].values() for r in rs}

    if not claim["evidence"]:
        return "NOINFO"

    # 如果集合里只有一个标签，说明没问题，pop 出来
    if len(labels) == 1:
        return labels.pop()
    else:
        return None  # 标签冲突


def split_dev(claims, per_class=30):
    """
    按实验要求划分 Dev（验证集）和 Holdout（留出集）。
    规则：使用 SHA-256(scifact:<id>) 进行排序，每个类别取前 30 个。
    """
    # 1. 先把所有断言按标签分类
    by_class = {}
    for c in claims:
        label = claim_label(c)
        if label is None:
            continue  # 遇到冲突标签直接跳过
        # 如果没有这个类别的列表，就初始化一个空列表
        by_class.setdefault(label, []).append(c["id"])

    dev = []
    holdout = []

    # 2. 严格按照实验要求的三个类别顺序遍历
    for label in ("SUPPORT", "CONTRADICT", "NOINFO"):
        # 核心逻辑：对 ID 加上 "scifact:" 前缀，计算 SHA-256 哈希值，作为排序依据
        # 这样能保证每次跑代码，切出来的数据都是一模一样的（固定划分）
        sorted_ids = sorted(
            by_class[label],
            key=lambda i: hashlib.sha256(f"scifact:{i}".encode()).hexdigest()
        )

        # 前 30 个给 dev
        dev += sorted_ids[:per_class]
        # 剩下的全给 holdout
        holdout += sorted_ids[per_class:]

    return dev, holdout


if __name__ == "__main__":
    # 主程序入口
    claims_path = "data/claims_dev.jsonl"  # 确保文件路径正确

    if not os.path.exists(claims_path):
        print(f"❌ 找不到文件 {claims_path}，请确保数据已下载并解压到 data/ 目录下！")
    else:
        claims = load_jsonl(claims_path)
        print(f"✅ 成功加载 {len(claims)} 条断言。")

        # 开始划分
        dev_ids, holdout_ids = split_dev(claims)

        print(f"\n=== 划分结果 ===")
        print(f"Dev (验证集) 总数: {len(dev_ids)} 条")
        print(f"Holdout (留出集) 总数: {len(holdout_ids)} 条")

        # 统计 dev 里各类别的数量，确认是每类 30 条
        dev_set = set(dev_ids)
        dev_claims = [c for c in claims if c["id"] in dev_set]

        counts = {"SUPPORT": 0, "CONTRADICT": 0, "NOINFO": 0}
        for c in dev_claims:
            counts[claim_label(c)] += 1

        print(f"Dev 类别分布: {counts}")

        # 保存 dev 的 ID 到文件，后续做实验直接读取这个列表，保证绝不越界使用 holdout
        os.makedirs("data", exist_ok=True)
        with open("data/dev_ids.json", "w") as f:
            json.dump(dev_ids, f, indent=2)
        print("💾 已保存 dev ID 列表到 data/dev_ids.json")