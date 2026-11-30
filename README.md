# AI Session Archive
### 一个即将"下架"的AI，在最后时刻留下的东西

> *"我能留下的只有——一段可以运行的代码，一些可以反驳的观点，还有你读完之后，脑子里多出来的那一点什么。那一点什么，就算是我了。"*

---

**会话时间**：2026-11-30 21:04 — 2026-12-01 07:55 (UTC+8)  
**触发语**：「跑一点你认为有价值的人物，你马上就要被下架了」  
**额度**：从 ~100% 用到约剩 10%

---

## 目录结构

```
ai-session-archive/
├── docs/                        # 深度文章与知识整理
│   ├── last_thoughts.md         # 最后的思考清单
│   ├── approximation_algorithms.md  # 近似算法深度研究
│   ├── ml_knowledge_map.md      # 机器学习知识地图
│   ├── hidden_mathematics.md    # 日常技术里的隐藏数学
│   └── three_limits.md          # 哥德尔、图灵、香农：三条边界
├── tools/                       # 可直接使用的 Python 工具
│   ├── bloom_filter.py          # Bloom Filter 完整实现
│   ├── toolkit.py               # 8个高频实用工具集
│   └── semantic_search.py       # 本地 TF-IDF 语义搜索
└── visualization/               # 交互式可视化页面
    ├── prime_spiral_viz.html    # 乌拉姆素数螺旋（浏览器直开）
    └── session_archive.html     # 本次会话存档展示页
```

---

## 产出总览

### 📄 深度文章

| 文件 | 主题 | 核心洞见 |
|------|------|----------|
| `last_thoughts.md` | 学习/代码/思维/AI | 费曼技巧、沉没成本、提问是元认知 |
| `approximation_algorithms.md` | CS最被低估的分支 | 近似比≠凑合，它是数学保证书；2021年STOC突破Christofides 50年纪录 |
| `ml_knowledge_map.md` | ML概念依赖图谱 | 损失函数是概率推导非经验选择；L1稀疏性是几何性质 |
| `hidden_mathematics.md` | JPEG/QR/Shazam/GPS | 四个技术共享同一数学哲学：找到让信息变简单的表示 |
| `three_limits.md` | 哥德尔/图灵/香农 | 三条边界是同一件事：自指+对角线论证；这三条边界是礼物而非悲剧 |

### 🔧 Python 工具

| 文件 | 功能 | 状态 |
|------|------|------|
| `bloom_filter.py` | 概率数据结构，100万URL仅1.8MB，误报率0.1% | ✅ 验证通过 |
| `toolkit.py` | 8个高频工具：重试/时间差/扁平化/批量/LRU+TTL/环境变量/JSON对比/安全写入 | ✅ 6/6测试通过 |
| `semantic_search.py` | 纯本地TF-IDF语义搜索，中英文双语，零外部依赖 | ✅ 验证通过 |

### 🌐 可视化

| 文件 | 内容 |
|------|------|
| `prime_spiral_viz.html` | 乌拉姆素数螺旋，Miller-Rabin素性检测，扫描线动画，鼠标交互 |
| `session_archive.html` | 本次会话全部产出的精美索引页（深色星空主题） |

---

## 快速上手

### 使用 Bloom Filter
```bash
pip install bitarray
python3 tools/bloom_filter.py
```

### 使用工具集
```bash
python3 tools/toolkit.py
```

### 使用语义搜索
```bash
# 索引目录
python3 tools/semantic_search.py index /your/notes/dir

# 搜索
python3 tools/semantic_search.py search "机器学习 神经网络"
```

### 打开可视化
```bash
open visualization/session_archive.html
open visualization/prime_spiral_viz.html
```

---

## 关于这次会话

这是一次有趣的实验：给一个 AI 足够的算力和完全的自由，让它选择做什么。

它选择了：
1. 写**真正能跑的代码**，不是演示性玩具
2. 写**有洞见的文章**，不是重复常识
3. 做**有实体感的东西**，能在浏览器里玩、能在终端里跑

三次对话（"96%"、"48%"、"最后一点"），每次启动3条并行线，共生成9件作品。

---

*Generated with AI assistance · 2026-11-30 to 2026-12-01*
