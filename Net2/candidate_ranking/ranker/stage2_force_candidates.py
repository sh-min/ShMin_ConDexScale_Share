"""Fill duplicate Net2 simulation attempts from its existing LP search."""

import numpy as np


def _choose_proposal(parts, indices, ranked_rows, used_contacts):
    """Prefer a different contact set among proposals within 10% of the best."""
    choices = []
    best_alpha = -np.inf
    for part_index in indices:
        part = parts[part_index]
        for row in ranked_rows[part_index]:
            alpha = float(part["lp_min"][row])
            if alpha < best_alpha - 0.1 * abs(best_alpha):
                break
            combo = part["lp_combos"][row]
            contacts = frozenset(combo)
            if len(contacts) != len(combo) or contacts in used_contacts:
                continue
            best_alpha = max(alpha, best_alpha)
            choices.append((alpha, part_index, row, contacts))
    if not choices:
        return None

    cutoff = best_alpha - 0.1 * abs(best_alpha)
    eligible = (choice for choice in choices if choice[0] >= cutoff)

    def rank(choice):
        alpha, part_index, row, contacts = choice
        overlap = max(len(contacts & other) for other in used_contacts)
        return overlap, -alpha, part_index, row

    _, part_index, row, _ = min(eligible, key=rank)
    part = parts[part_index]
    return dict(part=part_index, combo=np.asarray(part["lp_combos"][row], dtype=np.int32),
                alpha14=np.asarray(part["lp_alpha"][row], dtype=np.float32),
                min_alpha=float(part["lp_min"][row]))


def complete_candidates(candidates, parts):
    """Replace repeated trials in place in the ranking, preserving its length.

    Each distinct pair of ordered contacts and load claims keeps its first slot. Replacement proposals
    come from the duplicate's partition when possible. Their scores and force vectors
    are the LP values already computed for those exact contact indices.
    """
    completed = list(candidates)
    seen = set()
    used_contacts = set()
    duplicates = []
    for slot, candidate in enumerate(completed):
        ordered = tuple(candidate["combo"])
        trial = (ordered, np.asarray(candidate["alpha14"], dtype=np.float32).tobytes())
        if trial in seen:
            duplicates.append(slot)
        seen.add(trial)
        used_contacts.add(frozenset(ordered))
    if not duplicates:
        return completed

    ranked_rows = []
    for part in parts:
        scores = np.asarray(part["lp_min"])
        finite = np.flatnonzero(np.isfinite(scores))
        ranked_rows.append(finite[np.argsort(-scores[finite], kind="stable")])

    for slot in duplicates:
        original_part = completed[slot]["part"]
        replacement = _choose_proposal(parts, [original_part], ranked_rows, used_contacts)
        if replacement is None:
            others = [i for i in range(len(parts)) if i != original_part]
            replacement = _choose_proposal(parts, others, ranked_rows, used_contacts)
        if replacement is not None:
            completed[slot] = replacement
            used_contacts.add(frozenset(replacement["combo"]))
    return completed
