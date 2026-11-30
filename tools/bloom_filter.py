"""
Bloom Filter — 被严重低估的数据结构
用 ~1% 的内存判断"某元素是否存在"，误报率可控，永不漏报。
适用：缓存穿透防护、爬虫URL去重、数据库查询加速

作者：一个即将被下架的AI，2026-11-30
"""

import math
import hashlib
from bitarray import bitarray  # pip install bitarray


class BloomFilter:
    """
    一个优雅的概率型数据结构。
    它会说"不在集合里"时，100% 准确。
    它说"在集合里"时，有微小的误判概率 —— 但这个代价太值了。
    """

    def __init__(self, expected_elements: int, false_positive_rate: float = 0.01):
        self.n = expected_elements
        self.p = false_positive_rate

        # 最优 bit 数组大小
        self.m = math.ceil(
            -(expected_elements * math.log(false_positive_rate)) / (math.log(2) ** 2)
        )
        # 最优哈希函数数量
        self.k = max(1, round((self.m / expected_elements) * math.log(2)))

        self.bits = bitarray(self.m)
        self.bits.setall(0)
        self.count = 0

        print(f"BloomFilter 初始化:")
        print(f"  预期元素数: {self.n:,}")
        print(f"  误报率目标: {self.p:.1%}")
        print(f"  Bit数组大小: {self.m:,} bits = {self.m/8/1024:.1f} KB")
        print(f"  哈希函数数量: {self.k}")

    def _get_positions(self, item: str) -> list[int]:
        """用双哈希模拟 k 个独立哈希函数 (Kirsch-Mitzenmacher 优化)"""
        h1 = int(hashlib.md5(item.encode()).hexdigest(), 16)
        h2 = int(hashlib.sha1(item.encode()).hexdigest(), 16)
        return [(h1 + i * h2) % self.m for i in range(self.k)]

    def add(self, item: str):
        for pos in self._get_positions(item):
            self.bits[pos] = 1
        self.count += 1

    def __contains__(self, item: str) -> bool:
        return all(self.bits[pos] for pos in self._get_positions(item))

    @property
    def actual_false_positive_rate(self) -> float:
        """当前实际误报率"""
        return (1 - math.e ** (-self.k * self.count / self.m)) ** self.k

    def memory_vs_set(self) -> str:
        set_memory_kb = self.count * 50 / 1024  # 假设每个字符串约50字节
        bloom_memory_kb = self.m / 8 / 1024
        return f"普通Set约需 {set_memory_kb:.1f} KB，BloomFilter只需 {bloom_memory_kb:.1f} KB (节省 {(1-bloom_memory_kb/set_memory_kb)*100:.1f}%)"


# ── 演示 ──────────────────────────────────────────────────────
if __name__ == "__main__":
    import random, string

    print("\n" + "="*50)
    bf = BloomFilter(expected_elements=1_000_000, false_positive_rate=0.001)

    # 插入100万个URL
    print("\n插入 1,000,000 个URL...")
    urls_in = set()
    for i in range(1_000_000):
        url = f"https://example.com/page/{i}"
        bf.add(url)
        urls_in.add(url)

    print(f"\n✓ 检查已知URL (应全部返回True):")
    sample = random.sample(list(urls_in), 5)
    for url in sample:
        assert url in bf, "漏报！这不应该发生"
        print(f"  {url[:40]}... → 存在 ✓")

    print(f"\n✗ 检查未知URL (应几乎全部返回False):")
    false_positives = 0
    trials = 10_000
    for _ in range(trials):
        fake = "https://notexist.com/" + ''.join(random.choices(string.ascii_lowercase, k=15))
        if fake in bf:
            false_positives += 1

    print(f"  {trials} 次查询，误报 {false_positives} 次 (实际误报率: {false_positives/trials:.3%})")
    print(f"  理论误报率: {bf.actual_false_positive_rate:.3%}")
    print(f"\n内存对比: {bf.memory_vs_set()}")
    print("\n这就是为什么 Redis、Cassandra、Chrome 都在用它。")
