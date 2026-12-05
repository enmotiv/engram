"""Retrieval scoring: did the evidence turns come back in the top k?"""

from __future__ import annotations

from collections import defaultdict

from benchmarks.datasets import Question


def rank_units(retrieved: list, node_keys: dict, turn_session: dict[str, str]) -> tuple[list[str], list[str]]:
    """Map a ranked list of node ids to ranked, de-duplicated turn and session keys."""
    turns: list[str] = []
    sessions: list[str] = []
    for node in retrieved:
        for key in sorted(node_keys.get(node, ())):
            if key not in turns:
                turns.append(key)
            s = turn_session.get(key)
            if s is not None and s not in sessions:
                sessions.append(s)
    return turns, sessions


def score_question(
    q: Question, ranked_turns: list[str], ranked_sessions: list[str], ks: list[int]
) -> dict | None:
    """Metrics for one question; None when it has no evidence to find.

    Note: k counts turns, not nodes. A node maps to one turn unless the same
    text occurs in several turns (stored once) or a long turn was split.
    """
    if not q.evidence_turns and not q.evidence_sessions:
        return None
    out: dict[str, float] = {}
    for k in ks:
        if q.evidence_turns:
            top = set(ranked_turns[:k])
            found = len(top & q.evidence_turns)
            out[f"turn_hit@{k}"] = float(found > 0)
            out[f"turn_recall@{k}"] = found / len(q.evidence_turns)
            out[f"turn_all@{k}"] = float(found == len(q.evidence_turns))
        if q.evidence_sessions:
            top_s = set(ranked_sessions[:k])
            found_s = len(top_s & q.evidence_sessions)
            out[f"session_hit@{k}"] = float(found_s > 0)
            out[f"session_recall@{k}"] = found_s / len(q.evidence_sessions)
    return out


def aggregate(rows: list[tuple[str, dict]]) -> dict:
    """Mean of each metric, overall and per category. rows: (category, metrics)."""
    by_cat: dict[str, list[dict]] = defaultdict(list)
    for cat, m in rows:
        by_cat[cat].append(m)
        by_cat["__all__"].append(m)
    result = {}
    for cat, ms in by_cat.items():
        keys = sorted({k for m in ms for k in m})
        result[cat] = {"n": len(ms)}
        for k in keys:
            vals = [m[k] for m in ms if k in m]
            result[cat][k] = round(sum(vals) / len(vals), 4) if vals else None
    return result
