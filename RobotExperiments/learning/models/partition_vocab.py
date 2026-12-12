"""Enumerate connected observed groups and look up their pretrained class IDs."""
import json

import numpy as np

PALM = "palm"
FINGER_ORDER = ["index", "middle", "ring", "little"]


def _adjacency(rest_units):
    """rest(비엄지) 유닛들의 인접 그래프 dict."""
    fingers = [f for f in FINGER_ORDER if f in rest_units]
    adj = {u: set() for u in rest_units}
    for a, b in zip(fingers[:-1], fingers[1:]):   # 접촉 손가락끼리 연속(틈 닫힘)
        adj[a].add(b)
        adj[b].add(a)
    if PALM in rest_units:
        for f in fingers:
            adj[PALM].add(f)
            adj[f].add(PALM)
    return adj


def _connected(block, adj):
    block = set(block)
    if len(block) <= 1:
        return True
    seen, stack = set(), [next(iter(block))]
    while stack:
        u = stack.pop()
        if u in seen:
            continue
        seen.add(u)
        stack.extend(adj[u] & block - seen)
    return seen == block


def _set_partitions(items, k):
    """items 를 k개 비공백 블록으로 나누는 모든 집합 분할 (순서 무시)."""
    if k == 1:
        yield [list(items)]
        return
    if len(items) < k:
        return
    first, rest = items[0], items[1:]
    # first 가 단독 블록
    for sub in _set_partitions(rest, k - 1):
        yield [[first]] + sub
    # first 를 기존 블록에 합류
    for sub in _set_partitions(rest, k):
        for i in range(len(sub)):
            yield sub[:i] + [[first] + sub[i]] + sub[i + 1 :]


def canon(partition):
    """파티션(블록 리스트) -> 정규형 tuple."""
    return tuple(sorted(tuple(sorted(b)) for b in partition))


def enumerate_valid(units_present, anchor0, n_anchors):
    """접촉 부위 집합 + 고정 앵커 부위 -> 유효 파티션(정규형) 목록.

    contraction_gt.units.enumerate_partitions 와 같은 규칙 (앵커0 단독 고정,
    나머지를 인접 그래프 위의 연결 그룹 n-1개로 분할).
    """
    units = list(units_present)
    if len(units) < n_anchors or anchor0 not in units:
        return []
    rest = [u for u in units if u != anchor0]
    adj = _adjacency(rest)
    out, seen = [], set()
    for part in _set_partitions(rest, n_anchors - 1):
        if all(_connected(b, adj) for b in part):
            key = frozenset(frozenset(b) for b in part)
            if key not in seen:
                seen.add(key)
                out.append(canon([[anchor0]] + [list(b) for b in part]))
    return out


class PartitionVocab:
    def __init__(self, classes):
        self.classes = [tuple(tuple(b) for b in c) for c in classes]
        self.index = {c: i for i, c in enumerate(self.classes)}
        self.n_of = np.array([len(c) for c in self.classes])   # 클래스별 앵커 수

    def __len__(self):
        return len(self.classes)

    def id_of(self, partition):
        return self.index[canon(partition)]

    @classmethod
    def load(cls, path):
        data = json.loads(path.read_text())
        return cls([tuple(tuple(b) for b in c) for c in data["classes"]])
