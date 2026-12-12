"""Contact feature conventions, patch interpolation, and observed decoder masks from ConDexScale."""
import json
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parents[1] / "data"
N_PATCH, N_UNIT, N_NODE = 128, 6, 135
K_LOCAL = 16
REL_PATCH_ADJ, REL_PATCH_NON, REL_UNIT_CON, REL_UNIT_NON = 0, 1, 2, 3
REL_UNIT_UNIT, REL_CLS, REL_SELF = 4, 5, 6

_META = json.loads((DATA / "hand_links.json").read_text())
_LINK_NAMES, _LINK_UNIT = _META["link_names"], _META["link_finger_id"]


def _phalanx_bin(name):
    if name.endswith("distal"):
        return 0
    if name.endswith("middle"):
        return 1
    return 2


_LINK_BIN = np.array([_phalanx_bin(n) for n in _LINK_NAMES])


UNITS = ["index", "middle", "ring", "little", "thumb", "palm"]
RHO_REL, MARGIN_REL = 0.15, 0.05      # GT 탐색 반경 규칙 + 여유 마진 (명세 1.3)
KNN = 6


def fps(points, k):
    sel = [0]                                    # 결정적: 0번 점에서 시작
    d = np.linalg.norm(points - points[0], axis=1)
    for _ in range(k - 1):
        i = int(d.argmax())
        sel.append(i)
        d = np.minimum(d, np.linalg.norm(points - points[i], axis=1))
    return np.array(sel)


def patch_interp_weights(pts, centers, k=3):
    """점마다 가장 가까운 패치 중심 k개와 섞음 가중치 → (idx [P,k] int64, w [P,k] float32).

    w_i ∝ 1/d_i − 1/d_{k+1} (≥0): 경계(d_A = d_B)에서 반반, 패치 중심에서 자기 패치로 수렴,
    k번째 이웃이 바뀌는 지점에서도 가중치가 0이 되어 연속.
    """
    d = np.linalg.norm(pts[:, None] - centers[None], axis=-1)        # [P,C]
    order = np.argsort(d, axis=1)[:, :k + 1]
    dk = np.maximum(np.take_along_axis(d, order, 1), 1e-9)
    w = np.maximum(1.0 / dk[:, :k] - 1.0 / dk[:, k:k + 1], 0.0)
    w = w / np.maximum(w.sum(1, keepdims=True), 1e-12)
    return order[:, :k].astype(np.int64), w.astype(np.float32)


_RANK = {"index": 0, "middle": 1, "ring": 2, "little": 3, "palm": 4, "thumb": -1}


def canonical_order(blocks):
    """그룹(부위 이름 목록)들의 순서 → 규칙 순서의 인덱스 목록. 엄지 그룹 먼저, 나머지는 손가락 순위."""
    def key(i):
        b = blocks[i]
        return (0 if "thumb" in b else 1, min(_RANK[u] for u in b))
    return sorted(range(len(blocks)), key=key)


def observed_group_masks(contacts, row, unit_groups, n_groups, points, radius):
    """Build each active group's inference mask from observed link contacts only."""
    points = np.asarray(points, dtype=np.float64)
    link_units = np.asarray(_LINK_UNIT, dtype=np.int64)
    valid_units = (link_units >= 0) & (link_units < len(unit_groups))
    link_groups = np.full(len(link_units), -1, dtype=np.int64)
    link_groups[valid_units] = np.asarray(unit_groups)[link_units[valid_units]]
    active = contacts["link_contact"][row].astype(bool)
    masks = np.ones((n_groups, len(points)), dtype=bool)
    unobserved = []
    for group in range(n_groups):
        use = active & (link_groups == group)
        if not use.any():
            unobserved.append(group)
            continue
        masks[group] = _observed_surface_mask(contacts, row, use, points, radius)
    return masks, unobserved


def _observed_surface_mask(contacts, row, use, points, radius):
    positions = contacts["link_contact_point"][row, use]
    areas = contacts["link_area"][row, use]
    total = areas.sum()
    centroid = ((areas / total)[:, None] * positions).sum(0) if total > 0 else positions.mean(0)
    distances = np.linalg.norm(points - centroid, axis=1)
    spread = np.linalg.norm(positions - centroid, axis=1).max()
    mask = distances <= max(spread, RHO_REL * radius) + MARGIN_REL * radius
    if not mask.any():
        mask[np.argsort(distances)[:32]] = True
    return mask


def observed_subset_masks(contacts, row, points, radius):
    """Build the shared-contact Net1 masks indexed by the bitset of hand units."""
    points = np.asarray(points, dtype=np.float64)
    units = np.asarray(_LINK_UNIT)
    active = (units >= 0) & (units < N_UNIT) & contacts["link_contact"][row].astype(bool)
    link_bits = np.zeros(len(units), dtype=np.int64)
    link_bits[active] = 1 << units[active]
    masks = np.zeros((1 << N_UNIT, len(points)), dtype=bool)
    ids = np.arange(1, len(masks))  # Row zero is the padded empty group.
    observed_ids = ids & np.bitwise_or.reduce(link_bits, initial=0)
    for observed in np.unique(observed_ids):
        use = (link_bits & observed) != 0
        mask = _observed_surface_mask(contacts, row, use, points, radius) if use.any() else True
        masks[ids[observed_ids == observed]] = mask
    return masks
