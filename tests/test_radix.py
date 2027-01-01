"""Radix tree 的单元测试（FR-5）：命中、分裂、引用保护、容量计费。"""

import pytest

from ass.cache.radix import NodeMeta, RadixTree, Segment


def segs(*pairs: tuple[str, int]) -> list[Segment]:
    return [Segment(stream, length) for stream, length in pairs]


def test_empty_tree_match_returns_zero() -> None:
    tree = RadixTree(capacity_tokens=1000)
    result = tree.match(segs(("a", 10)))
    assert result.hit_tokens == 0
    assert result.path == []


def test_insert_then_full_match() -> None:
    tree = RadixTree(capacity_tokens=1000)
    tree.insert(segs(("a", 5), ("b", 7)), now=1.0)
    result = tree.match(segs(("a", 5), ("b", 7)), now=2.0)
    assert result.hit_tokens == 12
    assert tree.used_tokens == 12


def test_extending_key_partial_hit() -> None:
    """会话对话流延伸：长 key 命中已缓存的短前缀（PRD 验收：命中计算）。"""
    tree = RadixTree(capacity_tokens=1000)
    tree.insert(segs(("a", 5), ("s", 7)), now=1.0)
    result = tree.match(segs(("a", 5), ("s", 11)), now=2.0)
    assert result.hit_tokens == 12
    assert tree.used_tokens == 12


def test_divergent_stream_stops_matching() -> None:
    tree = RadixTree(capacity_tokens=1000)
    tree.insert(segs(("a", 5), ("b", 7)), now=1.0)
    result = tree.match(segs(("a", 5), ("c", 3)), now=2.0)
    assert result.hit_tokens == 5


def test_shared_prefix_split() -> None:
    """共享前缀分裂（PRD 验收项）：短 key 插入后两个 key 都可完整命中。"""
    tree = RadixTree(capacity_tokens=1000)
    tree.insert(segs(("a", 10)), now=1.0)
    tree.insert(segs(("a", 4), ("b", 6)), now=2.0)
    assert tree.used_tokens == 16  # a(4) + a(6 尾段) + b(6)
    assert tree.match(segs(("a", 10)), now=3.0).hit_tokens == 10
    assert tree.match(segs(("a", 4), ("b", 6)), now=3.0).hit_tokens == 10


def test_chained_same_stream_after_split() -> None:
    """分裂后同 stream 链式续接的 key 仍能正确命中。"""
    tree = RadixTree(capacity_tokens=1000)
    tree.insert(segs(("s", 100)), now=1.0)
    tree.insert(segs(("s", 60), ("t", 5)), now=2.0)
    assert tree.match(segs(("s", 80)), now=3.0).hit_tokens == 80
    assert tree.match(segs(("s", 60), ("t", 5)), now=3.0).hit_tokens == 65


def test_pin_protects_node_from_eviction() -> None:
    """引用保护（PRD 验收项）：pin 的节点不可淘汰。"""
    tree = RadixTree(capacity_tokens=1000)
    tree.insert(segs(("a", 10)), now=1.0, pin=True)
    assert tree.evictable_leaves() == []
    with pytest.raises(ValueError, match="not evictable"):
        tree.evict(tree._root.children["a"])
    tree.release(tree._root.children.values())
    assert len(tree.evictable_leaves()) == 1


def test_evict_non_leaf_raises() -> None:
    tree = RadixTree(capacity_tokens=1000)
    tree.insert(segs(("a", 5), ("b", 7)), now=1.0)
    with pytest.raises(ValueError, match="not evictable"):
        tree.evict(tree._root.children["a"])


def test_evict_frees_tokens() -> None:
    tree = RadixTree(capacity_tokens=1000)
    tree.insert(segs(("a", 5), ("b", 7)), now=1.0)
    leaf = tree._root.children["a"].children["b"]
    freed = tree.evict(leaf)
    assert freed == 7
    assert tree.used_tokens == 5
    # 父节点成为新的可淘汰叶子
    assert tree.evictable_leaves() == [tree._root.children["a"]]


def test_release_without_pin_raises() -> None:
    tree = RadixTree(capacity_tokens=1000)
    tree.insert(segs(("a", 5)), now=1.0)
    with pytest.raises(ValueError, match="not pinned"):
        tree.release([tree._root.children["a"]])


def test_insert_beyond_capacity_raises() -> None:
    tree = RadixTree(capacity_tokens=10)
    tree.insert(segs(("a", 8)), now=1.0)
    with pytest.raises(ValueError, match="only"):
        tree.insert(segs(("b", 5)), now=2.0)


def test_match_updates_last_access() -> None:
    tree = RadixTree(capacity_tokens=1000)
    tree.insert(segs(("a", 5)), now=1.0)
    assert tree._root.children["a"].last_access == 1.0
    tree.match(segs(("a", 5)), now=9.0)
    assert tree._root.children["a"].last_access == 9.0


def test_meta_recorded_on_nodes() -> None:
    tree = RadixTree(capacity_tokens=1000)
    tree.insert(segs(("a", 5)), now=1.0, meta=NodeMeta(priority=3, agent_type="coding"))
    node = tree._root.children["a"]
    assert node.priority == 3
    assert node.agent_type == "coding"


def test_zero_length_segments_ignored() -> None:
    tree = RadixTree(capacity_tokens=1000)
    tree.insert(segs(("a", 5), ("b", 0)), now=1.0)
    assert tree.used_tokens == 5
    assert tree.match(segs(("a", 0)), now=2.0).hit_tokens == 0


def test_sweep_expired_removes_old_unreferenced_leaves() -> None:
    tree = RadixTree(capacity_tokens=1000)
    tree.insert(segs(("a", 5)), now=1.0)
    tree.insert(segs(("b", 7)), now=10.0)
    freed = tree.sweep_expired(now=12.0, ttl=3.0)  # a(1.0) 间隔 11 过期，b(10.0) 间隔 2 存活
    assert freed == 5
    assert tree.used_tokens == 7
    assert tree.match(segs(("a", 5)), now=12.0).hit_tokens == 0
    assert tree.match(segs(("b", 7)), now=12.0).hit_tokens == 7


def test_sweep_expired_cascades_to_parent_and_skips_pinned() -> None:
    tree = RadixTree(capacity_tokens=1000)
    tree.insert(segs(("s", 100)), now=1.0)
    tree.insert(segs(("s", 60), ("t", 5)), now=2.0)  # 拆分出 s(60)/s(40) 链
    # pin 住 t 所在路径的 s(60)：t 与 s(60) 受保护，仅 s(40) 尾段过期
    tree.match(segs(("s", 60), ("t", 5)), now=2.0, pin=True)
    freed = tree.sweep_expired(now=20.0, ttl=5.0)
    assert freed == 40
    assert tree.used_tokens == 65
    # 释放引用后再次清扫：剩余部分全部过期
    tree.release([tree._root.children["s"], tree._root.children["s"].children["t"]])
    assert tree.sweep_expired(now=40.0, ttl=5.0) == 65
    assert tree.used_tokens == 0


def test_deep_session_chain_survives_iteration_and_sweep() -> None:
    """逐轮延伸的会话流产生深度≈轮数的链；递归遍历版本在 >1000 轮时
    会触发 RecursionError（本仓库的研究对象恰是长会话负载）。"""
    turns = 1500  # 超过 Python 默认递归深度
    tree = RadixTree(capacity_tokens=10_000_000)
    for turn in range(1, turns + 1):
        # 与 serving._segments 同构：每轮一个全长 sess 段 → 链式派生子节点
        tree.insert(segs(("sess:deep", turn * 3)), now=float(turn))
    # 增量记账：每轮只物化 3 token 的增量；链上唯一叶子是最深节点
    assert tree.used_tokens == 3 * turns
    leaves = tree.evictable_leaves()
    assert len(leaves) == 1 and leaves[0].token_count == 3
    # TTL 扫描同样不崩，且整链自深向浅全部过期回收
    used_before = tree.used_tokens
    freed = tree.sweep_expired(now=float(turns) + 100.0, ttl=10.0)
    assert freed == used_before
    assert tree.used_tokens == 0

def test_evict_stale_handle_does_not_delete_replacement() -> None:
    tree = RadixTree(100)
    old = tree.insert(segs(("a", 5)))[0]
    assert tree.evict(old) == 5
    replacement = tree.insert(segs(("a", 8)))[0]
    with pytest.raises(ValueError):
        tree.evict(old)
    assert tree.used_tokens == 8
    assert tree.match(segs(("a", 8))).path == [replacement]
    assert not old.evictable


def test_expired_handles_cannot_be_grown_or_evicted() -> None:
    tree = RadixTree(100)
    node = tree.insert(segs(("a", 5)), now=0)[0]
    assert tree.sweep_expired(now=10, ttl=1) == 5
    with pytest.raises(ValueError):
        tree.grow(node, 3)
    with pytest.raises(ValueError):
        tree.evict(node)
    assert tree.used_tokens == 0
    assert tree.match(segs(("a", 8))).hit_tokens == 0


def test_foreign_nodes_never_mutate_either_tree() -> None:
    a, b = RadixTree(100), RadixTree(100)
    a.insert(segs(("x", 4)))
    foreign = b.insert(segs(("x", 9)))[0]
    with pytest.raises(ValueError):
        a.evict(foreign)
    with pytest.raises(ValueError):
        a.grow(foreign, 5)
    b.match(segs(("x", 9)), pin=True)
    local = a.match(segs(("x", 4)), pin=True).path[0]
    with pytest.raises(ValueError):
        a.release(iter([local, foreign]))
    assert local.refcount == foreign.refcount == 1
    assert a.used_tokens == 4 and b.used_tokens == 9
    assert a.match(segs(("x", 4))).hit_tokens == 4
    assert b.match(segs(("x", 9))).hit_tokens == 9


def test_release_validates_entire_batch_before_decrementing() -> None:
    tree = RadixTree(100)
    a, b = tree.insert(segs(("a", 5), ("b", 6)), pin=True)
    with pytest.raises(ValueError):
        tree.release([a, b, b])
    assert a.refcount == b.refcount == 1
    tree.match(segs(("a", 5), ("b", 6)), pin=True)
    tree.release(iter([a, b, a, b]))
    assert a.refcount == b.refcount == 0


def test_grow_rejects_root_and_capacity_overflow() -> None:
    tree = RadixTree(10)
    leaf = tree.insert(segs(("a", 8)), pin=True)[0]
    with pytest.raises(ValueError):
        tree.grow(tree._root, 1)
    with pytest.raises(ValueError):
        tree.grow(leaf, 3)
    assert tree.used_tokens == 8
    assert leaf.token_count == 8
    assert tree.grow(leaf, 2) is leaf
    assert tree.used_tokens == 10


def test_split_tail_retains_valid_ownership_and_new_chain_can_release() -> None:
    tree = RadixTree(100)
    tail = tree.insert(segs(("a", 10)), pin=True)[0]
    top, branch = tree.insert(segs(("a", 4), ("b", 3)), pin=True)
    assert tail.parent is top
    tree.release([tail, top, branch])
    assert tree.evict(tail) == 6
    grown = tree.grow(top, 2)
    assert grown is not None and grown.parent is top
    grown.refcount += 1
    tree.release([grown])
    assert tree.evict(grown) == 2
    assert tree.match(segs(("a", 4), ("b", 3))).hit_tokens == 7
    assert tree.used_tokens == 7


def test_occupied_chain_returns_none_even_when_cache_is_full() -> None:
    tree = RadixTree(10)
    tree.insert(segs(("a", 10)))
    top = tree.insert(segs(("a", 4)))[0]
    assert tree.used_tokens == 10
    assert tree.grow(top, 1) is None
    assert tree.used_tokens == 10
    assert tree.match(segs(("a", 10))).hit_tokens == 10


def test_release_rejects_root_even_if_refcount_is_nonzero() -> None:
    tree = RadixTree(100)
    tree._root.refcount = 1  # Simulate a malformed caller-provided handle.
    with pytest.raises(ValueError):
        tree.release([tree._root])
    assert tree._root.refcount == 1
