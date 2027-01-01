"""Radix tree KV cache 模型。

设计要点：

- **前缀段元素**：树以 :class:`Segment`（stream, length）为最小单位。同一
  ``stream`` 的 token 按位置对齐——任意短前缀是长前缀的前缀。模拟器无需
  真实 token 内容即可精确表达前缀复用结构（agent 前导流、会话对话流），
  同时保住 10 万请求级的性能（每请求仅常数个段）。
- **节点 = 前缀段**：按 token 数计费容量；部分命中时分裂节点（共享前缀
  分裂）。
- **引用计数**：在途请求 pin 的节点不可淘汰；释放时逐节点归还。
  节点分裂时尾段保留旧身份（引用计数、子树、FIFO 序），上半段视为新节点。
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from itertools import count
from typing import NamedTuple


class Segment(NamedTuple):
    """一段同源前缀 token 流（同 stream 按位置对齐）。"""

    stream: str
    length: int


@dataclass(frozen=True)
class NodeMeta:
    """insert 时附带在节点上的请求元数据（供优先级驱逐策略使用）。"""

    priority: int = 1
    agent_type: str = "default"


class MatchResult(NamedTuple):
    """前缀匹配结果：命中 token 数与覆盖路径上的节点。"""

    hit_tokens: int
    path: list["RadixNode"]


class RadixNode:
    """radix tree 节点：一个前缀段及其缓存记账信息。"""

    __slots__ = (
        "segment",
        "parent",
        "children",
        "refcount",
        "last_access",
        "created_seq",
        "priority",
        "agent_type",
        "_owner",
    )

    def __init__(
        self,
        segment: Segment,
        parent: "RadixNode | None",
        now: float,
        seq: int,
        priority: int,
        agent_type: str,
    ) -> None:
        self.segment = segment
        self.parent = parent
        # A root owns a unique identity, inherited by all live descendants.
        # Detachment clears it; membership checks never walk long radix chains.
        self._owner = parent._owner if parent is not None else object()
        self.children: dict[str, RadixNode] = {}
        self.refcount = 0
        self.last_access = now
        self.created_seq = seq
        self.priority = priority
        self.agent_type = agent_type

    @property
    def token_count(self) -> int:
        return self.segment.length

    @property
    def is_leaf(self) -> bool:
        return not self.children

    @property
    def evictable(self) -> bool:
        """仅根以外的、无引用的叶子节点可淘汰。"""
        return self.parent is not None and self.refcount == 0 and self.is_leaf


class RadixTree:
    """按 token 数计费容量的 radix tree。"""

    def __init__(self, capacity_tokens: int) -> None:
        if capacity_tokens <= 0:
            raise ValueError(f"capacity_tokens must be positive, got {capacity_tokens}")
        self.capacity_tokens = capacity_tokens
        self._root = RadixNode(Segment("", 0), None, 0.0, -1, 1, "root")
        self._used = 0
        self._seq = count()

    @property
    def used_tokens(self) -> int:
        return self._used

    @property
    def free_tokens(self) -> int:
        return self.capacity_tokens - self._used

    def match(self, key: Sequence[Segment], now: float = 0.0, pin: bool = False) -> MatchResult:
        """返回 key 在树中的最长前缀命中；``pin`` 时对覆盖路径加引用计数。"""
        covered, path = self._walk([seg for seg in key if seg.length > 0])
        for node in path:
            node.last_access = now
        if pin:
            for node in path:
                node.refcount += 1
        return MatchResult(covered, path)

    def insert(
        self,
        key: Sequence[Segment],
        now: float = 0.0,
        meta: NodeMeta | None = None,
        pin: bool = False,
    ) -> list[RadixNode]:
        """把 key 计入缓存（复用/延伸/分裂已有路径）。

        返回本次新物化的节点（新建节点与分裂出的上半段）；若 ``pin`` 为真
        则对这些节点加引用计数。与 ``match(pin=True)`` 搭配时，调用方应
        释放 match.path + 返回值的并集。
        """
        segments = [seg for seg in key if seg.length > 0]
        total = sum(seg.length for seg in segments)
        covered, _ = self._walk(list(segments))
        if self._used + (total - covered) > self.capacity_tokens:
            raise ValueError(
                f"insert needs {total - covered} tokens but only "
                f"{self.free_tokens} free (capacity={self.capacity_tokens})"
            )
        node = self._root
        materialized: list[RadixNode] = []
        idx = 0
        while idx < len(segments):
            seg = segments[idx]
            child = node.children.get(seg.stream)
            if child is None:
                child = self._spawn(seg, node, now, meta)
                materialized.append(child)
                node = child
                idx += 1
                continue
            clen = child.segment.length
            if seg.length == clen:
                self._touch(child, now, meta)
                node = child
                idx += 1
            elif seg.length > clen:
                self._touch(child, now, meta)
                node = child
                segments[idx] = Segment(seg.stream, seg.length - clen)
            else:
                # key 段短于已有节点：分裂出上半段，key 沿上半段继续
                top = self._split(child, seg.length)
                self._touch(top, now, meta)
                materialized.append(top)
                node = top
                idx += 1
        if pin:
            for fresh in materialized:
                fresh.refcount += 1
        return materialized

    def evict(self, node: RadixNode) -> int:
        """摘除一个可淘汰叶子节点，返回释放的 token 数。"""
        self._require_live_node(node)
        if not node.evictable:
            raise ValueError("node is not evictable (must be an unreferenced leaf)")
        assert node.parent is not None
        del node.parent.children[node.segment.stream]
        self._used -= node.segment.length
        node.parent = None
        node._owner = None
        return node.segment.length

    def release(self, nodes: Iterable[RadixNode]) -> None:
        """归还一批 pin 的节点（引用计数减一）。"""
        # Count first so invalid/stale/foreign handles or excess repeated
        # releases cannot partially mutate a previously valid prefix.
        counts = Counter(nodes)
        for node, count in counts.items():
            self._require_live_node(node)
            if node.refcount < count:
                raise ValueError("release called on a node that is not pinned enough times")
        for node, count in counts.items():
            node.refcount -= count

    def evictable_leaves(self) -> list[RadixNode]:
        """按深度优先（插入序）列出所有可淘汰叶子。"""
        return list(self._iter_leaves(self._root))

    def grow(self, leaf: RadixNode, add_tokens: int) -> RadixNode | None:
        """decode 期 KV 增长：把叶子段就地延长 ``add_tokens``。

        返回增长后代表该前缀末端的节点（通常是原叶子；若叶子已被后续
        插入占用则改为链式追加同 stream 子节点并返回它——match 的链式
        续接语义保证命中不受影响）。同 stream 槽位已被**他者**的链式
        子节点占据时返回 ``None``（同会话轮次重叠时可能发生）：无法
        在位延伸也不可覆盖，调用方按"本段增长不缓存"处理。调用方须
        保证容量；若发生实际增长且容量不足，抛出 ValueError。
        """
        self._require_live_node(leaf)
        if add_tokens <= 0:
            return leaf
        if not leaf.is_leaf and leaf.segment.stream in leaf.children:
            return None  # 槽位被后续轮次的链式子节点占用，不可覆盖
        if add_tokens > self.free_tokens:
            raise ValueError("grow exceeds available cache capacity")
        if leaf.is_leaf:
            stream, length = leaf.segment
            leaf.segment = Segment(stream, length + add_tokens)
            self._used += add_tokens
            return leaf
        child = RadixNode(
            segment=Segment(leaf.segment.stream, add_tokens),
            parent=leaf,
            now=leaf.last_access,
            seq=next(self._seq),
            priority=leaf.priority,
            agent_type=leaf.agent_type,
        )
        leaf.children[child.segment.stream] = child
        self._used += add_tokens
        return child

    def sweep_expired(self, now: float, ttl: float) -> int:
        """TTL 主动清除：摘除所有"距上次访问超过 ttl"的无引用叶子。

        后序遍历保证父节点在子树清空后若同样过期也一并回收；
        返回释放的 token 数。被在途请求引用的节点不受影响。

        遍历用显式栈实现：逐轮延伸的会话流产生深度≈轮数的链，
        递归版在长会话（>1000 轮）上会触发 RecursionError。
        """
        freed = 0
        # 先序收集（父先于子），倒序处理即后序：任何节点都在其全部
        # 后代之后判定，子树被清空的父节点若同样过期则一并回收。
        order: list[RadixNode] = [self._root]
        index = 0
        while index < len(order):
            node = order[index]
            index += 1
            order.extend(node.children.values())
        for node in reversed(order):
            if node.parent is None:
                continue  # 根节点不回收
            if (
                not node.children
                and node.refcount == 0
                and now - node.last_access > ttl
            ):
                freed += self.evict(node)
        return freed

    # ---- 内部实现 ----

    def _require_live_node(self, node: RadixNode) -> None:
        if (
            node._owner is not self._root._owner
            or node.parent is None
            or node.parent.children.get(node.segment.stream) is not node
        ):
            raise ValueError("node is not a live member of this tree")

    def _iter_leaves(self, node: RadixNode) -> Iterator[RadixNode]:
        # 迭代器栈 DFS：与递归版产出顺序逐一对齐（兄弟按插入序、深度优先，
        # 叶子与内部子树交错），但不受链深限制。
        stack: list[Iterator[RadixNode]] = [iter(node.children.values())]
        while stack:
            child = next(stack[-1], None)
            if child is None:
                stack.pop()
                continue
            if child.is_leaf:
                if child.refcount == 0:
                    yield child
            else:
                stack.append(iter(child.children.values()))

    def _walk(self, segments: list[Segment]) -> tuple[int, list[RadixNode]]:
        """无副作用地计算最长前缀覆盖（注意：会消费传入的 segments 副本语义）。"""
        node = self._root
        covered = 0
        path: list[RadixNode] = []
        idx = 0
        while idx < len(segments):
            seg = segments[idx]
            child = node.children.get(seg.stream)
            if child is None:
                break
            clen = child.segment.length
            if seg.length > clen:
                covered += clen
                path.append(child)
                node = child
                segments[idx] = Segment(seg.stream, seg.length - clen)
            elif seg.length == clen:
                covered += clen
                path.append(child)
                node = child
                idx += 1
            else:
                covered += seg.length
                path.append(child)
                break
        return covered, path

    def _spawn(
        self, segment: Segment, parent: RadixNode, now: float, meta: NodeMeta | None
    ) -> RadixNode:
        node = RadixNode(
            segment=segment,
            parent=parent,
            now=now,
            seq=next(self._seq),
            priority=meta.priority if meta else 1,
            agent_type=meta.agent_type if meta else "default",
        )
        parent.children[segment.stream] = node
        self._used += segment.length
        return node

    def _split(self, node: RadixNode, keep: int) -> RadixNode:
        """把 node 拆成 keep 长度的上半段 + 尾段；尾段保留旧身份。

        返回新创建的上半段（已挂到原父节点下），token 总量不变。
        """
        stream, length = node.segment
        top = RadixNode(
            segment=Segment(stream, keep),
            parent=node.parent,
            now=node.last_access,
            seq=next(self._seq),
            priority=node.priority,
            agent_type=node.agent_type,
        )
        node.parent.children[stream] = top
        node.parent = top
        node.segment = Segment(stream, length - keep)
        top.children = {node.segment.stream: node}
        return top

    @staticmethod
    def _touch(node: RadixNode, now: float, meta: NodeMeta | None) -> None:
        node.last_access = now
        if meta is not None:
            node.priority = meta.priority
            node.agent_type = meta.agent_type
