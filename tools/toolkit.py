"""
toolkit.py — 实用 Python 小工具集
每个工具独立可用，文件末尾有完整演示。
"""

from __future__ import annotations

import functools
import hashlib
import json
import math
import os
import random
import shutil
import tempfile
import time
import traceback
from collections.abc import Callable, Iterable
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock
from typing import Any, Iterator, TypeVar

# ─────────────────────────────────────────────
# 1. 智能重试装饰器
# ─────────────────────────────────────────────

F = TypeVar("F", bound=Callable[..., Any])


def retry(
    max_attempts: int = 3,
    exceptions: tuple[type[BaseException], ...] = (Exception,),
    base_delay: float = 1.0,
    max_delay: float = 60.0,
    backoff: float = 2.0,
    jitter: bool = True,
) -> Callable[[F], F]:
    """
    指数退避重试装饰器。

    设计意图：
    - backoff 控制指数增长速率，jitter 在延迟上加随机抖动，
      避免多个并发任务在相同时刻同时重试（惊群效应）。
    - 只捕获 exceptions 中指定的异常类型，其余异常直接抛出。

    参数：
        max_attempts  最大尝试次数（含首次）
        exceptions    需要重试的异常类型元组
        base_delay    首次重试等待秒数
        max_delay     等待上限（秒）
        backoff       退避乘数，每次重试 delay *= backoff
        jitter        是否在延迟上加 ±50% 随机抖动
    """

    def decorator(func: F) -> F:
        @functools.wraps(func)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            delay = base_delay
            last_exc: BaseException | None = None
            for attempt in range(1, max_attempts + 1):
                try:
                    return func(*args, **kwargs)
                except exceptions as exc:
                    last_exc = exc
                    if attempt == max_attempts:
                        break
                    actual_delay = min(delay, max_delay)
                    if jitter:
                        actual_delay *= random.uniform(0.5, 1.5)
                    print(
                        f"[retry] {func.__name__} 第{attempt}次失败: {exc!r}，"
                        f"{actual_delay:.2f}s 后重试…"
                    )
                    time.sleep(actual_delay)
                    delay *= backoff
            raise last_exc  # type: ignore[misc]

        return wrapper  # type: ignore[return-value]

    return decorator


# ─────────────────────────────────────────────
# 2. 人类可读的时间差（中英文双语）
# ─────────────────────────────────────────────

_TIME_THRESHOLDS_ZH = [
    (45, "刚刚", "刚刚"),
    (90, "1 分钟前", "1 分钟后"),
    (45 * 60, "{n} 分钟前", "{n} 分钟后"),
    (90 * 60, "1 小时前", "1 小时后"),
    (22 * 3600, "{n} 小时前", "{n} 小时后"),
    (36 * 3600, "1 天前", "1 天后"),
    (25 * 86400, "{n} 天前", "{n} 天后"),
    (45 * 86400, "1 个月前", "1 个月后"),
    (345 * 86400, "{n} 个月前", "{n} 个月后"),
    (548 * 86400, "1 年前", "1 年后"),
    (math.inf, "{n} 年前", "{n} 年后"),
]

_TIME_THRESHOLDS_EN = [
    (45, "just now", "just now"),
    (90, "1 minute ago", "in 1 minute"),
    (45 * 60, "{n} minutes ago", "in {n} minutes"),
    (90 * 60, "1 hour ago", "in 1 hour"),
    (22 * 3600, "{n} hours ago", "in {n} hours"),
    (36 * 3600, "1 day ago", "in 1 day"),
    (25 * 86400, "{n} days ago", "in {n} days"),
    (45 * 86400, "1 month ago", "in 1 month"),
    (345 * 86400, "{n} months ago", "in {n} months"),
    (548 * 86400, "1 year ago", "in 1 year"),
    (math.inf, "{n} years ago", "in {n} years"),
]

_DIVISORS = [1, 60, 60, 3600, 3600, 86400, 86400, 86400 * 30, 86400 * 30, 86400 * 365, 86400 * 365]


def human_time_diff(
    dt: datetime | float,
    now: datetime | float | None = None,
    lang: str = "zh",
) -> str:
    """
    返回人类可读的时间差字符串，支持中英文。

    设计意图：
    - 根据差值大小自动选择合适的粒度（秒→分→时→天→月→年），
      避免显示"3600 秒前"这种对人不友好的结果。
    - dt / now 同时兼容 datetime 对象和 Unix 时间戳（float）。

    参数：
        dt    目标时间（datetime 或 Unix 时间戳）
        now   参照时间，默认为当前 UTC 时间
        lang  'zh' 中文 / 'en' 英文
    """
    to_ts = lambda x: x.timestamp() if isinstance(x, datetime) else float(x)
    now_ts = to_ts(now) if now else time.time()
    target_ts = to_ts(dt)
    diff = now_ts - target_ts
    is_past = diff >= 0
    abs_diff = abs(diff)

    thresholds = _TIME_THRESHOLDS_ZH if lang == "zh" else _TIME_THRESHOLDS_EN

    for i, (limit, past_tpl, future_tpl) in enumerate(thresholds):
        if abs_diff < limit:
            tpl = past_tpl if is_past else future_tpl
            n = round(abs_diff / _DIVISORS[i]) if _DIVISORS[i] > 1 else int(abs_diff)
            return tpl.replace("{n}", str(max(n, 1)))

    return "未知" if lang == "zh" else "unknown"


# ─────────────────────────────────────────────
# 3. 扁平化任意嵌套结构
# ─────────────────────────────────────────────


def flatten(
    obj: Any,
    sep: str = ".",
    prefix: str = "",
    _result: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    将任意嵌套的 dict/list 结构拍平为单层 dict。

    设计意图：
    - 递归处理 dict（键拼接）和 list（下标作为键），
      遇到叶子节点（非 dict/list）时写入结果。
    - sep 参数让调用方控制路径分隔符，便于对接不同命名约定。

    示例：
        flatten({"a": {"b": [1, 2]}})
        → {"a.b.0": 1, "a.b.1": 2}
    """
    if _result is None:
        _result = {}

    if isinstance(obj, dict):
        for k, v in obj.items():
            new_key = f"{prefix}{sep}{k}" if prefix else str(k)
            flatten(v, sep=sep, prefix=new_key, _result=_result)
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            new_key = f"{prefix}{sep}{i}" if prefix else str(i)
            flatten(v, sep=sep, prefix=new_key, _result=_result)
    else:
        _result[prefix] = obj

    return _result


# ─────────────────────────────────────────────
# 4. 批量处理器 with 进度 & 错误收集
# ─────────────────────────────────────────────


def batch_process(
    items: Iterable[Any],
    func: Callable[[Any], Any],
    *,
    batch_size: int = 50,
    desc: str = "Processing",
    raise_on_error: bool = False,
) -> tuple[list[Any], list[dict[str, Any]]]:
    """
    批量处理迭代器，带进度条和错误收集，不因单条失败而中断。

    设计意图：
    - 先将 iterable 转为列表以获取总数，支持进度显示。
    - 每处理 batch_size 条刷新一次进度行（原地覆盖），
      避免大量 items 时刷屏。
    - 错误以结构化方式收集（index + item + traceback），
      便于事后排查。

    返回：
        (results, errors)
        results  成功结果列表（失败位置填 None）
        errors   [{"index": i, "item": x, "error": "..."}]
    """
    items_list = list(items)
    total = len(items_list)
    results: list[Any] = [None] * total
    errors: list[dict[str, Any]] = []

    start = time.time()
    for i, item in enumerate(items_list):
        try:
            results[i] = func(item)
        except Exception as exc:
            if raise_on_error:
                raise
            errors.append({"index": i, "item": item, "error": traceback.format_exc()})

        # 每批次或末尾刷新进度
        if (i + 1) % batch_size == 0 or i == total - 1:
            pct = (i + 1) / total * 100
            elapsed = time.time() - start
            bar_len = 30
            filled = int(bar_len * (i + 1) / total)
            bar = "█" * filled + "░" * (bar_len - filled)
            print(
                f"\r{desc}: [{bar}] {i+1}/{total} ({pct:.1f}%) "
                f"耗时 {elapsed:.1f}s  失败 {len(errors)} 条",
                end="",
                flush=True,
            )
    print()  # 换行
    return results, errors


# ─────────────────────────────────────────────
# 5. LRU 缓存 + TTL
# ─────────────────────────────────────────────


def lru_cache_ttl(maxsize: int = 128, ttl: float = 300.0) -> Callable[[F], F]:
    """
    带 TTL 过期的 LRU 缓存装饰器。

    设计意图：
    - 在标准 lru_cache 之上包一层时间戳检查：
      缓存命中时若已过期则删除旧条目、重新计算。
    - 用 (args, kwargs_key) 做字典键追踪每条记录的入缓存时间，
      _timestamps 与 lru_cache 共享生命周期。
    - 线程安全：用 Lock 保护 _timestamps 读写。

    参数：
        maxsize  LRU 最大缓存条目数
        ttl      缓存有效期（秒），超时后下次访问自动刷新
    """

    def decorator(func: F) -> F:
        cached_func = functools.lru_cache(maxsize=maxsize)(func)
        timestamps: dict[tuple, float] = {}
        lock = Lock()

        @functools.wraps(func)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            # 将 kwargs 序列化为可哈希的键
            key = args + tuple(sorted(kwargs.items()))
            with lock:
                ts = timestamps.get(key)
                if ts is not None and time.time() - ts > ttl:
                    # 过期：清除整个 lru_cache（简单策略），删除时间戳
                    cached_func.cache_clear()
                    timestamps.clear()
                    ts = None

                result = cached_func(*args, **kwargs)

                if ts is None:
                    timestamps[key] = time.time()
            return result

        wrapper.cache_info = cached_func.cache_info  # type: ignore[attr-defined]
        wrapper.cache_clear = lambda: (cached_func.cache_clear(), timestamps.clear())  # type: ignore[attr-defined]
        return wrapper  # type: ignore[return-value]

    return decorator


# ─────────────────────────────────────────────
# 6. 环境变量类型化读取
# ─────────────────────────────────────────────

_BOOL_TRUE = {"1", "true", "yes", "on", "y"}
_BOOL_FALSE = {"0", "false", "no", "off", "n"}


def env(
    key: str,
    default: Any = None,
    type_: type | None = None,
    required: bool = False,
    list_sep: str = ",",
) -> Any:
    """
    类型化读取环境变量，支持 int/float/bool/list 自动转换。

    设计意图：
    - 生产代码中环境变量永远是字符串，手动转换既繁琐又容易漏掉。
    - 通过 type_ 参数一次性完成转换 + 校验，对 bool 做宽松解析
      （"true"/"yes"/"1" 均视为 True）。
    - required=True 时若变量不存在直接抛出 KeyError，
      防止服务带着错误配置静默启动。

    参数：
        key       环境变量名
        default   默认值（变量不存在且 required=False 时返回）
        type_     目标类型：int / float / bool / list / str
        required  True 时变量不存在抛 KeyError
        list_sep  list 类型的分隔符，默认逗号
    """
    raw = os.environ.get(key)
    if raw is None:
        if required:
            raise KeyError(f"必填环境变量 {key!r} 未设置")
        return default

    if type_ is None:
        return raw
    if type_ is bool:
        low = raw.strip().lower()
        if low in _BOOL_TRUE:
            return True
        if low in _BOOL_FALSE:
            return False
        raise ValueError(f"环境变量 {key!r}={raw!r} 无法解析为 bool")
    if type_ is list:
        return [item.strip() for item in raw.split(list_sep) if item.strip()]
    return type_(raw)


# ─────────────────────────────────────────────
# 7. 简单 JSON 差异对比
# ─────────────────────────────────────────────


def json_diff(
    old: dict[str, Any],
    new: dict[str, Any],
    path: str = "",
) -> dict[str, dict[str, Any]]:
    """
    递归比较两个 dict，返回结构化差异。

    设计意图：
    - 对同层键进行集合运算（added/removed），对共同键递归比较。
    - 使用扁平化路径（同 flatten 的 "a.b.c" 格式）定位差异位置，
      方便日志记录和人工审查。
    - 返回字典格式：{"added": {path: new_val}, "removed": {path: old_val},
                      "changed": {path: {"old": x, "new": y}}}

    注意：只对 dict 层级递归，list 视为原子值整体比较。
    """
    result: dict[str, dict[str, Any]] = {"added": {}, "removed": {}, "changed": {}}

    old_keys = set(old.keys())
    new_keys = set(new.keys())

    for k in new_keys - old_keys:
        full = f"{path}.{k}" if path else k
        result["added"][full] = new[k]

    for k in old_keys - new_keys:
        full = f"{path}.{k}" if path else k
        result["removed"][full] = old[k]

    for k in old_keys & new_keys:
        full = f"{path}.{k}" if path else k
        ov, nv = old[k], new[k]
        if isinstance(ov, dict) and isinstance(nv, dict):
            sub = json_diff(ov, nv, path=full)
            for category in ("added", "removed", "changed"):
                result[category].update(sub[category])
        elif ov != nv:
            result["changed"][full] = {"old": ov, "new": nv}

    return result


# ─────────────────────────────────────────────
# 8. 文件安全写入（原子替换）
# ─────────────────────────────────────────────


def safe_write(
    path: str | Path,
    content: str | bytes,
    encoding: str = "utf-8",
    suffix: str = ".tmp",
) -> Path:
    """
    将内容安全地写入文件：先写临时文件，再原子替换。

    设计意图：
    - 直接 open(path, "w") 写到一半崩溃会留下损坏文件；
      原子替换（os.replace）在同一文件系统上是原子操作，
      保证读者要么看到旧文件、要么看到新文件，永远不会看到中间态。
    - 临时文件与目标文件放在同一目录，确保 rename 是同一挂载点内的操作
      （跨挂载点 rename 在某些 OS 上会失败）。
    - 自动处理 str/bytes 两种内容类型。

    返回：最终写入的 Path 对象。
    """
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)

    # 在同一目录创建临时文件
    fd, tmp_path = tempfile.mkstemp(suffix=suffix, dir=target.parent)
    try:
        if isinstance(content, str):
            content = content.encode(encoding)
        with os.fdopen(fd, "wb") as f:
            f.write(content)
        os.replace(tmp_path, target)
    except Exception:
        # 失败时清理临时文件
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        raise

    return target


# ─────────────────────────────────────────────
# __main__ 演示
# ─────────────────────────────────────────────

if __name__ == "__main__":
    SEP = "─" * 60

    # ── 1. 智能重试装饰器 ──────────────────────────────────
    print(SEP)
    print("【1】智能重试装饰器")

    _counter = {"n": 0}

    @retry(max_attempts=4, exceptions=(ValueError,), base_delay=0.1, jitter=True)
    def flaky_function(succeed_on: int) -> str:
        _counter["n"] += 1
        if _counter["n"] < succeed_on:
            raise ValueError(f"模拟失败，第 {_counter['n']} 次")
        return f"成功！共尝试 {_counter['n']} 次"

    result = flaky_function(3)
    print(f"结果：{result}")

    # ── 2. 人类可读时间差 ──────────────────────────────────
    print(SEP)
    print("【2】人类可读时间差")
    now = time.time()
    cases = [
        (now - 10, "zh"),
        (now - 65, "zh"),
        (now - 3700, "en"),
        (now - 86400 * 3, "en"),
        (now + 86400 * 15, "zh"),
        (now + 86400 * 400, "en"),
    ]
    for ts, lang in cases:
        print(f"  {lang}: {human_time_diff(ts, lang=lang)}")

    # ── 3. 扁平化嵌套结构 ──────────────────────────────────
    print(SEP)
    print("【3】扁平化嵌套结构")
    nested = {
        "user": {
            "name": "Alice",
            "scores": [98, 87, 92],
            "address": {"city": "Beijing", "zip": "100000"},
        },
        "active": True,
    }
    flat = flatten(nested)
    for k, v in flat.items():
        print(f"  {k!r}: {v!r}")

    # 自定义分隔符
    flat2 = flatten(nested, sep="/")
    print(f"  (sep='/') 第一条: {next(iter(flat2.items()))}")

    # ── 4. 批量处理器 ──────────────────────────────────────
    print(SEP)
    print("【4】批量处理器 with 进度 & 错误收集")

    def process_item(x: int) -> int:
        if x % 7 == 0:
            raise ValueError(f"{x} 是 7 的倍数，拒绝处理")
        return x * x

    data = list(range(50))
    results, errors = batch_process(data, process_item, batch_size=10, desc="平方计算")
    success_count = sum(1 for r in results if r is not None)
    print(f"  成功 {success_count} 条，失败 {len(errors)} 条")
    if errors:
        print(f"  首条错误: index={errors[0]['index']}, item={errors[0]['item']}")

    # ── 5. LRU 缓存 + TTL ─────────────────────────────────
    print(SEP)
    print("【5】LRU 缓存 + TTL")
    call_count = {"n": 0}

    @lru_cache_ttl(maxsize=32, ttl=2.0)
    def expensive_query(key: str) -> str:
        call_count["n"] += 1
        return f"result_for_{key}_{call_count['n']}"

    r1 = expensive_query("foo")
    r2 = expensive_query("foo")  # 命中缓存
    print(f"  第1次: {r1}")
    print(f"  第2次（缓存）: {r2}  （调用次数: {call_count['n']}）")
    print(f"  缓存信息: {expensive_query.cache_info()}")
    print("  等待 2.1 秒让缓存过期…")
    time.sleep(2.1)
    r3 = expensive_query("foo")  # TTL 过期，重新计算
    print(f"  第3次（过期后）: {r3}  （调用次数: {call_count['n']}）")

    # ── 6. 环境变量类型化读取 ──────────────────────────────
    print(SEP)
    print("【6】环境变量类型化读取")
    os.environ["DEMO_PORT"] = "8080"
    os.environ["DEMO_DEBUG"] = "true"
    os.environ["DEMO_RATE"] = "0.95"
    os.environ["DEMO_TAGS"] = "web, api, v2"

    port = env("DEMO_PORT", type_=int)
    debug = env("DEMO_DEBUG", type_=bool)
    rate = env("DEMO_RATE", type_=float)
    tags = env("DEMO_TAGS", type_=list)
    missing = env("DEMO_MISSING", default="fallback")

    print(f"  PORT={port!r} ({type(port).__name__})")
    print(f"  DEBUG={debug!r} ({type(debug).__name__})")
    print(f"  RATE={rate!r} ({type(rate).__name__})")
    print(f"  TAGS={tags!r} ({type(tags).__name__})")
    print(f"  MISSING={missing!r}")

    # ── 7. JSON 差异对比 ──────────────────────────────────
    print(SEP)
    print("【7】JSON 差异对比")
    old_config = {
        "version": "1.0",
        "db": {"host": "localhost", "port": 5432, "name": "mydb"},
        "cache": {"ttl": 300},
        "deprecated_flag": True,
    }
    new_config = {
        "version": "1.1",
        "db": {"host": "prod-db.example.com", "port": 5432, "name": "mydb"},
        "cache": {"ttl": 600, "max_size": 1000},
        "feature_x": True,
    }
    diff = json_diff(old_config, new_config)
    print(f"  新增: {diff['added']}")
    print(f"  删除: {diff['removed']}")
    print(f"  变更: {diff['changed']}")

    # ── 8. 文件安全写入 ──────────────────────────────────
    print(SEP)
    print("【8】文件安全写入")
    target_file = Path("/tmp/toolkit_safe_write_demo.json")
    payload = json.dumps({"timestamp": time.time(), "msg": "atomic write works!"}, indent=2)
    written = safe_write(target_file, payload)
    read_back = written.read_text()
    print(f"  写入路径: {written}")
    print(f"  读回内容（前80字符）: {read_back[:80].strip()}…")
    print(f"  内容哈希一致: {hashlib.md5(payload.encode()).hexdigest() == hashlib.md5(read_back.encode()).hexdigest()}")

    print(SEP)
    print("✅  所有工具演示完毕！")
