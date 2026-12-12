"""Bounded canonical enumeration of link-consistent unit partitions."""

from functools import lru_cache


def partition_candidates(links, group_count, budget):
    """Cover every active unit once, never mix links; sample canonical partitions by rank."""
    if budget < 1 or group_count < 1:
        raise ValueError("partition_budget and group_count must be positive")
    links = tuple(links)
    if group_count > len(links) or len(set(links)) > group_count:
        return []

    @lru_cache(maxsize=None)
    def count(index, owners):
        if len(owners) + len(links) - index < group_count:
            return 0
        if index == len(links):
            return int(len(owners) == group_count)
        link = links[index]
        size = owners.count(link) * count(index + 1, owners) if link in owners else 0
        if len(owners) < group_count:
            size += count(index + 1, owners + (link,))
        return size

    def decode(rank):
        owners, groups = (), []
        for i, link in enumerate(links):
            candidates = [j for j, owner in enumerate(owners) if owner == link]
            if len(owners) < group_count:
                candidates.append(len(owners))
            for j in candidates:
                new_group = j == len(owners)
                updated = owners + (link,) if new_group else owners
                size = count(i + 1, updated)
                if rank >= size:
                    rank -= size
                    continue
                if new_group:
                    groups.append([])
                groups[j].append(i)
                owners = updated
                break
        return tuple(tuple(group) for group in groups)

    n = count(0, ())
    sample_size = min(n, budget)
    ranks = ((2 * i + 1) * n // (2 * sample_size) for i in range(sample_size))
    return [decode(rank) for rank in ranks]
