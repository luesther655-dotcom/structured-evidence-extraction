"""Find method passages that can support a retrieved excerpt from the same article."""
from collections import defaultdict


def related(replay, scored, selected):
    by_id = {e["id"]: e for e, _ in scored}
    strength = {e["id"]: max(scores) for e, scores in scored}
    by_reference = defaultdict(set)
    ref_ids = {}
    for e, _ in scored:
        if replay.BACK.search(e["section"]):
            continue
        refs = {cite["ref_id"] for cite in e["citations"].values() if cite.get("ref_id")}
        ref_ids[e["id"]] = refs
        for ref in refs:
            by_reference[ref].add(e["id"])

    priority = {}
    for seed in selected.values():
        i = seed["id"]
        if strength[i] < 4.0 or replay.BACK.search(seed["section"]):
            continue
        edges = {}
        for target_id in (i - 1, i + 1):
            e = by_id.get(target_id)
            if not e or e["type"] == "abstract" or replay.BACK.search(e["section"]):
                continue
            if e["ordinal"] == seed["ordinal"]:
                edges[target_id] = 2.4
            elif (abs(e["ordinal"] - seed["ordinal"]) == 1
                  and e["section"].strip().casefold() == seed["section"].strip().casefold()
                  and (replay.HEAD_METHOD.search(e["section"]) or strength[target_id] >= 3.4)):
                edges[target_id] = 1.5
        for ref in ref_ids.get(i, ()):
            targets = by_reference[ref]
            if 2 <= len(targets) <= 4:
                for target_id in targets - {i}:
                    if strength[target_id] >= 3.0:
                        edges[target_id] = max(edges.get(target_id, 0), 2.2)
        for target_id, edge in edges.items():
            if target_id in selected:
                continue
            rank = edge + 0.45 * min(strength[i], 9.0) + 0.55 * strength[target_id]
            priority[target_id] = max(priority.get(target_id, 0), rank)
    return [by_id[i] for i in sorted(priority, key=lambda i: (-priority[i], i))]
