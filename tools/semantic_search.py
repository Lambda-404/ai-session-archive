#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
语义搜索工具 - 基于 TF-IDF 的本地文件语义搜索
完全不依赖外部ML库，使用标准库实现

用法：
  python3 semantic_search.py index <目录路径>     # 索引目录下所有.txt/.md文件
  python3 semantic_search.py search <查询词>      # 搜索最相关的内容
  python3 semantic_search.py search <查询词> -n 5 # 返回前5条
  python3 semantic_search.py stats               # 显示索引统计
"""

import os
import sys
import re
import math
import pickle
import argparse
import tempfile
import shutil
from collections import Counter, defaultdict
from pathlib import Path

# ─────────────────────────── ANSI 颜色常量 ───────────────────────────
RESET   = "\033[0m"
BOLD    = "\033[1m"
RED     = "\033[91m"
GREEN   = "\033[92m"
YELLOW  = "\033[93m"
BLUE    = "\033[94m"
MAGENTA = "\033[95m"
CYAN    = "\033[96m"
WHITE   = "\033[97m"
DIM     = "\033[2m"

# 索引文件默认路径
INDEX_PATH = Path.home() / ".semantic_index.pkl"


# ═══════════════════════════════════════════════════════════════════
#  分词模块
# ═══════════════════════════════════════════════════════════════════

def tokenize(text: str) -> list[str]:
    """
    对文本进行分词，支持中英文混合：
    - 英文：按空格 + 标点切分，转小写
    - 中文：字符级 bigram（连续两个汉字组成一个 token）
    
    Bigram 策略的优势：无需词典，能捕捉"机器学习"中"机器"+"机器学"+"器学"+"器学习"等语义碎片，
    大幅提升中文短语的召回率。
    """
    tokens = []

    # 1. 英文词提取：匹配连续字母数字序列，转小写，过滤长度<2的词
    en_tokens = re.findall(r'[a-zA-Z0-9]+', text)
    tokens.extend(w.lower() for w in en_tokens if len(w) >= 2)

    # 2. 中文字符提取：先找连续汉字块，再滑动窗口生成 bigram
    chinese_blocks = re.findall(r'[\u4e00-\u9fff]+', text)
    for block in chinese_blocks:
        # 单个汉字也保留（作为 unigram）
        tokens.extend(block)
        # 滑动窗口生成 bigram
        for i in range(len(block) - 1):
            tokens.append(block[i:i+2])

    return tokens


# ═══════════════════════════════════════════════════════════════════
#  TF-IDF 核心实现
# ═══════════════════════════════════════════════════════════════════

def compute_tf(tokens: list[str]) -> dict[str, float]:
    """
    计算词频 TF（归一化版本）：
      TF(t, d) = count(t in d) / total_terms(d)
    
    归一化的作用：消除文档长度对词频的影响，
    使短文档和长文档的 TF 值具有可比性。
    """
    if not tokens:
        return {}
    total = len(tokens)
    counts = Counter(tokens)
    return {term: count / total for term, count in counts.items()}


def compute_idf(doc_count: int, df: int) -> float:
    """
    计算逆文档频率 IDF（加平滑版本）：
      IDF(t) = log((N+1) / (df+1)) + 1
    
    平滑（+1）的作用：
    - 防止 df=0 导致除零错误（虽然理论上不会出现）
    - 防止 df=N 时 IDF=0（非常常见词仍保留一点权重）
    - 加 1 偏移确保 IDF 始终 ≥ 1，避免权重为负
    """
    return math.log((doc_count + 1) / (df + 1)) + 1


def build_tfidf_vector(tf: dict[str, float], idf_table: dict[str, float]) -> dict[str, float]:
    """
    将 TF 和 IDF 合并为 TF-IDF 向量：
      TFIDF(t, d) = TF(t, d) × IDF(t)
    """
    return {term: tf_val * idf_table.get(term, 1.0) for term, tf_val in tf.items()}


def cosine_similarity(vec_a: dict[str, float], vec_b: dict[str, float]) -> float:
    """
    计算两个稀疏向量的余弦相似度：
      cosine(A, B) = (A·B) / (|A| × |B|)
    
    余弦相似度的优势：只关注向量方向（词的分布模式），
    不受向量模长（文档长度）影响，非常适合文本相似度计算。
    
    稀疏实现：只遍历两个向量的交集词，跳过零值，大幅提升效率。
    """
    # 计算点积（只遍历共同词）
    common_terms = set(vec_a.keys()) & set(vec_b.keys())
    dot_product = sum(vec_a[t] * vec_b[t] for t in common_terms)

    if dot_product == 0:
        return 0.0

    # 计算各自的模长
    norm_a = math.sqrt(sum(v * v for v in vec_a.values()))
    norm_b = math.sqrt(sum(v * v for v in vec_b.values()))

    if norm_a == 0 or norm_b == 0:
        return 0.0

    return dot_product / (norm_a * norm_b)


# ═══════════════════════════════════════════════════════════════════
#  索引管理
# ═══════════════════════════════════════════════════════════════════

class SemanticIndex:
    """语义索引，存储文档的 TF-IDF 向量和元数据"""

    def __init__(self):
        self.documents: dict[str, dict] = {}   # path -> {tokens, tf, snippet, ...}
        self.df_table: dict[str, int] = defaultdict(int)  # term -> 文档频率
        self.idf_table: dict[str, float] = {}  # term -> IDF 值
        self.tfidf_vectors: dict[str, dict] = {}  # path -> TF-IDF 向量
        self.total_docs: int = 0

    def add_document(self, path: str, content: str):
        """添加单个文档到索引"""
        tokens = tokenize(content)
        tf = compute_tf(tokens)

        # 记录元数据
        self.documents[path] = {
            "tokens": tokens,
            "tf": tf,
            "snippet": content[:300],   # 保存前300字符用于展示
            "char_count": len(content),
        }

        # 更新文档频率表
        for term in set(tokens):
            self.df_table[term] += 1

    def build_idf(self):
        """在所有文档添加完成后，统一计算 IDF 和 TF-IDF 向量"""
        self.total_docs = len(self.documents)

        # 计算每个词的 IDF
        self.idf_table = {
            term: compute_idf(self.total_docs, df)
            for term, df in self.df_table.items()
        }

        # 计算每个文档的 TF-IDF 向量
        self.tfidf_vectors = {
            path: build_tfidf_vector(doc["tf"], self.idf_table)
            for path, doc in self.documents.items()
        }

    def search(self, query: str, top_n: int = 5) -> list[tuple[str, float]]:
        """
        搜索最相关的文档：
        1. 对查询词做同样的分词 + TF-IDF 向量化
        2. 计算查询向量与所有文档向量的余弦相似度
        3. 返回按相似度降序排列的结果
        """
        query_tokens = tokenize(query)
        if not query_tokens:
            return []

        query_tf = compute_tf(query_tokens)
        query_vec = build_tfidf_vector(query_tf, self.idf_table)

        scores = []
        for path, doc_vec in self.tfidf_vectors.items():
            sim = cosine_similarity(query_vec, doc_vec)
            if sim > 0:
                scores.append((path, sim))

        scores.sort(key=lambda x: x[1], reverse=True)
        return scores[:top_n]


def load_index() -> SemanticIndex | None:
    """从磁盘加载已有索引"""
    if not INDEX_PATH.exists():
        return None
    try:
        with open(INDEX_PATH, "rb") as f:
            return pickle.load(f)
    except Exception as e:
        print(f"{RED}加载索引失败：{e}{RESET}")
        return None


def save_index(index: SemanticIndex):
    """将索引持久化到磁盘"""
    with open(INDEX_PATH, "wb") as f:
        pickle.dump(index, f)


# ═══════════════════════════════════════════════════════════════════
#  文件扫描
# ═══════════════════════════════════════════════════════════════════

SUPPORTED_EXTENSIONS = {".txt", ".md"}


def is_text_file(path: Path) -> bool:
    """
    检测文件是否为纯文本（非二进制）：
    读取前512字节，若包含空字节则判定为二进制文件。
    这是 Git 的同款检测策略，简单有效。
    """
    try:
        with open(path, "rb") as f:
            chunk = f.read(512)
        return b'\x00' not in chunk
    except Exception:
        return False


def scan_directory(dir_path: str) -> list[Path]:
    """递归扫描目录，返回所有支持的文本文件路径"""
    root = Path(dir_path)
    if not root.exists():
        raise FileNotFoundError(f"目录不存在：{dir_path}")
    if not root.is_dir():
        raise NotADirectoryError(f"不是目录：{dir_path}")

    files = []
    for path in root.rglob("*"):
        if path.suffix.lower() in SUPPORTED_EXTENSIONS and path.is_file():
            if is_text_file(path):
                files.append(path)
    return files


def read_file_safe(path: Path) -> str | None:
    """安全读取文件，自动尝试多种编码"""
    for encoding in ["utf-8", "gbk", "latin-1"]:
        try:
            return path.read_text(encoding=encoding)
        except (UnicodeDecodeError, PermissionError):
            continue
    return None


# ═══════════════════════════════════════════════════════════════════
#  彩色终端输出
# ═══════════════════════════════════════════════════════════════════

def highlight_query(text: str, query_tokens: list[str]) -> str:
    """在文本中高亮匹配的查询词（ANSI 颜色）"""
    # 对英文词做整词匹配高亮
    for token in set(query_tokens):
        if re.match(r'^[a-z0-9]+$', token):
            pattern = re.compile(re.escape(token), re.IGNORECASE)
            text = pattern.sub(f"{YELLOW}{BOLD}\\g<0>{RESET}", text)
        elif len(token) >= 2:
            text = text.replace(token, f"{YELLOW}{BOLD}{token}{RESET}")
    return text


def render_score_bar(score: float, width: int = 20) -> str:
    """
    将相似度分数渲染为 Unicode 块字符条形图：
      score=0.8, width=20 → ████████████████░░░░ 80%
    """
    filled = round(score * width)
    bar = "█" * filled + "░" * (width - filled)
    pct = f"{score * 100:.1f}%"
    # 根据分数高低着色
    if score >= 0.5:
        color = GREEN
    elif score >= 0.2:
        color = YELLOW
    else:
        color = DIM
    return f"{color}{bar}{RESET} {BOLD}{pct}{RESET}"


def print_result(rank: int, path: str, score: float, snippet: str, query_tokens: list[str]):
    """打印单条搜索结果"""
    filename = Path(path).name
    rel_path = path

    print(f"\n{CYAN}{BOLD}#{rank}{RESET}  {BOLD}{filename}{RESET}  {DIM}{rel_path}{RESET}")
    print(f"    相似度：{render_score_bar(score)}")

    # 截取并高亮展示片段（最多展示200字符）
    display = snippet[:200].replace("\n", " ").strip()
    display = highlight_query(display, query_tokens)
    print(f"    {DIM}...{RESET} {display} {DIM}...{RESET}")


def print_header(title: str):
    print(f"\n{MAGENTA}{BOLD}{'═' * 50}{RESET}")
    print(f"{MAGENTA}{BOLD}  {title}{RESET}")
    print(f"{MAGENTA}{BOLD}{'═' * 50}{RESET}")


# ═══════════════════════════════════════════════════════════════════
#  CLI 命令处理
# ═══════════════════════════════════════════════════════════════════

def cmd_index(dir_path: str):
    """索引目录中的所有文件"""
    print_header(f"索引目录：{dir_path}")

    try:
        files = scan_directory(dir_path)
    except (FileNotFoundError, NotADirectoryError) as e:
        print(f"{RED}错误：{e}{RESET}")
        sys.exit(1)

    if not files:
        print(f"{YELLOW}警告：目录中没有找到 .txt 或 .md 文件{RESET}")
        return

    index = SemanticIndex()
    success, failed = 0, 0

    for path in files:
        content = read_file_safe(path)
        if content is None:
            print(f"  {RED}✗{RESET} 读取失败：{path}")
            failed += 1
            continue
        index.add_document(str(path), content)
        print(f"  {GREEN}✓{RESET} 已索引：{path.name}  {DIM}({len(content)} 字符){RESET}")
        success += 1

    print(f"\n{CYAN}正在构建 TF-IDF 向量...{RESET}")
    index.build_idf()
    save_index(index)

    vocab_size = len(index.idf_table)
    print(f"\n{GREEN}{BOLD}索引完成！{RESET}")
    print(f"  文件数：{BOLD}{success}{RESET}  失败：{failed}")
    print(f"  词汇量：{BOLD}{vocab_size:,}{RESET} 个独立词元")
    print(f"  索引路径：{BOLD}{INDEX_PATH}{RESET}")


def cmd_search(query: str, top_n: int = 5):
    """执行语义搜索"""
    print_header(f"语义搜索：{query}")

    index = load_index()
    if index is None:
        print(f"{YELLOW}尚未建立索引。请先运行：{RESET}")
        print(f"  python3 semantic_search.py index <目录路径>")
        sys.exit(1)

    results = index.search(query, top_n=top_n)
    query_tokens = tokenize(query)

    if not results:
        print(f"{YELLOW}未找到相关内容。建议：{RESET}")
        print("  · 换用同义词或更短的词组")
        print("  · 确认已对正确目录建立索引")
        return

    print(f"{DIM}在 {index.total_docs} 个文档中找到 {len(results)} 条结果：{RESET}")

    for i, (path, score) in enumerate(results, 1):
        snippet = index.documents[path].get("snippet", "")
        print_result(i, path, score, snippet, query_tokens)

    print()


def cmd_stats():
    """显示索引统计信息"""
    print_header("索引统计")

    index = load_index()
    if index is None:
        print(f"{YELLOW}尚未建立索引。{RESET}")
        return

    print(f"  索引文件：{BOLD}{INDEX_PATH}{RESET}")
    print(f"  文档总数：{BOLD}{index.total_docs}{RESET}")
    print(f"  词汇总量：{BOLD}{len(index.idf_table):,}{RESET}")

    # 显示 IDF 最高的词（最具区分性）
    top_idf = sorted(index.idf_table.items(), key=lambda x: x[1], reverse=True)[:10]
    print(f"\n  {CYAN}IDF 最高的词（最具区分性）：{RESET}")
    for term, idf_val in top_idf:
        print(f"    {YELLOW}{term!r:<15}{RESET}  IDF={idf_val:.3f}")

    # 显示所有文档及其词元数
    print(f"\n  {CYAN}已索引文档：{RESET}")
    for path, doc in index.documents.items():
        name = Path(path).name
        n_tokens = len(doc["tokens"])
        chars = doc["char_count"]
        print(f"    {GREEN}✓{RESET} {name:<30} {n_tokens:>6} 词元  {chars:>6} 字符")
    print()


# ═══════════════════════════════════════════════════════════════════
#  自测（__main__ 入口）
# ═══════════════════════════════════════════════════════════════════

def run_self_test():
    """
    自测流程：
    1. 创建3个临时测试文件（含中英文混合内容）
    2. 建立索引
    3. 执行多个搜索查询，验证结果的合理性
    4. 清理临时文件和索引
    """
    print(f"\n{MAGENTA}{BOLD}{'═' * 60}{RESET}")
    print(f"{MAGENTA}{BOLD}  语义搜索工具 - 自测模式{RESET}")
    print(f"{MAGENTA}{BOLD}{'═' * 60}{RESET}\n")

    # ── 创建临时目录和测试文件 ──
    tmpdir = Path(tempfile.mkdtemp(prefix="semantic_test_"))
    print(f"{CYAN}创建临时测试目录：{tmpdir}{RESET}\n")

    test_files = {
        "machine_learning.txt": """
Machine learning is a branch of artificial intelligence.
It enables computers to learn from data without being explicitly programmed.
Common algorithms include decision trees, neural networks, and support vector machines.
Deep learning uses multiple layers of neural networks to learn representations of data.
机器学习是人工智能的核心分支，让计算机从数据中自动学习规律。
深度学习通过多层神经网络自动提取特征，在图像识别和自然语言处理领域取得突破。
        """,
        "python_programming.txt": """
Python is a high-level programming language known for its simplicity and readability.
It supports multiple programming paradigms including object-oriented and functional programming.
Python is widely used in data science, web development, and automation.
The Python standard library provides modules for math, file I/O, networking, and more.
Python因其简洁的语法和强大的生态系统，成为数据科学和机器学习领域的首选语言。
使用Python进行数据分析时，常用的工具包括pandas、numpy和matplotlib。
        """,
        "cooking_recipes.md": """
# 经典川菜食谱

## 麻婆豆腐
麻婆豆腐是四川传统名菜，主要食材包括豆腐、牛肉末、豆瓣酱、花椒。
烹饪步骤：热锅下油，炒香豆瓣酱，加入肉末翻炒，再放豆腐轻轻翻炒。
成菜特点：麻辣鲜香，豆腐嫩滑。

## Pasta Carbonara
A classic Italian pasta dish made with eggs, cheese, and pancetta.
Cook pasta until al dente, then mix with egg-cheese sauce off heat.
The key is temperature control - too hot and eggs scramble.

## 健康饮食建议
均衡摄入蛋白质、碳水化合物和脂肪，多吃蔬菜水果，保持健康体重。
        """,
    }

    # 写入测试文件
    for fname, content in test_files.items():
        fpath = tmpdir / fname
        fpath.write_text(content.strip(), encoding="utf-8")
        print(f"  {GREEN}✓{RESET} 创建：{fname}")

    # ── 建立索引 ──
    print(f"\n{CYAN}建立索引...{RESET}")
    index = SemanticIndex()
    for fname in test_files:
        fpath = tmpdir / fname
        content = fpath.read_text(encoding="utf-8")
        index.add_document(str(fpath), content)
    index.build_idf()

    print(f"  文档数：{index.total_docs}，词汇量：{len(index.idf_table)}")

    # ── 执行搜索测试 ──
    test_cases = [
        ("neural network deep learning",        "machine_learning.txt",  "英文技术词"),
        ("神经网络 机器学习",                     "machine_learning.txt",  "中文技术词"),
        ("python programming data science",     "python_programming.txt","英文编程词"),
        ("豆腐 川菜 麻辣",                        "cooking_recipes.md",    "中文菜肴词"),
        ("pasta recipe cooking",                "cooking_recipes.md",    "英文烹饪词"),
        ("人工智能 数据分析",                     "machine_learning.txt",  "中文数据词"),
    ]

    all_passed = True
    print(f"\n{CYAN}执行搜索测试（共 {len(test_cases)} 条）：{RESET}\n")

    for query, expected_file, label in test_cases:
        results = index.search(query, top_n=3)
        if not results:
            q_short = str(query)[:30]
            print(f"  {RED}✗{RESET} [{label}] 查询 {q_short!r}... → 无结果")
            all_passed = False
            continue

        top_path = Path(results[0][0]).name
        top_score = results[0][1]
        passed = top_path == expected_file

        status = f"{GREEN}✓" if passed else f"{RED}✗"
        mark = "PASS" if passed else "FAIL"
        q_disp = str(query)[:30]
        print(f"  {status} [{label}]{RESET}  查询：{BOLD}{q_disp}{RESET}")
        print(f"      期望：{expected_file}  得到：{top_path}  得分：{top_score:.4f}  [{mark}]")
        if not passed:
            all_passed = False

    # ── 清理 ──
    print(f"\n{CYAN}清理临时文件...{RESET}")
    shutil.rmtree(tmpdir)
    print(f"  {GREEN}✓{RESET} 已删除临时目录")

    # ── 汇总 ──
    print(f"\n{MAGENTA}{BOLD}{'═' * 60}{RESET}")
    if all_passed:
        print(f"{GREEN}{BOLD}  ✅ 所有测试通过！语义搜索工具运行正常。{RESET}")
    else:
        print(f"{RED}{BOLD}  ❌ 部分测试失败，请检查算法实现。{RESET}")
    print(f"{MAGENTA}{BOLD}{'═' * 60}{RESET}\n")

    return all_passed


# ═══════════════════════════════════════════════════════════════════
#  程序入口
# ═══════════════════════════════════════════════════════════════════

def main():
    # 无参数时运行自测
    if len(sys.argv) == 1:
        success = run_self_test()
        sys.exit(0 if success else 1)

    parser = argparse.ArgumentParser(
        description="基于 TF-IDF 的本地文件语义搜索工具",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例：
  python3 semantic_search.py index ~/Documents/notes
  python3 semantic_search.py search "机器学习 神经网络"
  python3 semantic_search.py search "python data science" -n 10
  python3 semantic_search.py stats
        """
    )
    subparsers = parser.add_subparsers(dest="command")

    # index 子命令
    p_index = subparsers.add_parser("index", help="索引目录下的文本文件")
    p_index.add_argument("dir", help="要索引的目录路径")

    # search 子命令
    p_search = subparsers.add_parser("search", help="语义搜索")
    p_search.add_argument("query", help="搜索查询词")
    p_search.add_argument("-n", "--top-n", type=int, default=5, help="返回前N条结果（默认5）")

    # stats 子命令
    subparsers.add_parser("stats", help="显示索引统计信息")

    args = parser.parse_args()

    if args.command == "index":
        cmd_index(args.dir)
    elif args.command == "search":
        cmd_search(args.query, top_n=args.top_n)
    elif args.command == "stats":
        cmd_stats()
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
