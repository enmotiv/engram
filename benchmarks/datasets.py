"""Dataset loaders for the retrieval benchmark.

Every loader turns a local file into a list of Episodes. An episode is one
conversation history (ingested into a fresh owner) plus the questions asked
against it. Nothing here downloads anything; see benchmarks/README.md for
where the public files come from and what they look like.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path


@dataclass
class Turn:
    key: str  # unique within the episode; evidence refers to it
    session: str  # session key; session-level evidence refers to it
    speaker: str
    text: str
    when: datetime | None = None


@dataclass
class Question:
    qid: str
    text: str
    category: str
    evidence_turns: set[str] = field(default_factory=set)
    evidence_sessions: set[str] = field(default_factory=set)


@dataclass
class Episode:
    eid: str
    turns: list[Turn]
    questions: list[Question]
    # The time the questions are asked; ages of turns are measured from it.
    now: datetime | None = None


# --- LongMemEval (S, M and oracle share one format) ---------------------------

_LME_DATE = re.compile(r"(\d{4})/(\d{1,2})/(\d{1,2})\s*(?:\([A-Za-z]+\))?\s*(\d{1,2}):(\d{2})")


def parse_longmemeval_date(raw: str | None) -> datetime | None:
    """'2024/02/01 (Thu) 09:15' -> datetime. None when it doesn't parse."""
    if not raw:
        return None
    m = _LME_DATE.search(raw)
    if not m:
        return None
    y, mo, d, h, mi = (int(g) for g in m.groups())
    return datetime(y, mo, d, h, mi)


def load_longmemeval(path: str | Path, *, roles: tuple[str, ...] = ("user", "assistant")) -> list[Episode]:
    """One episode per question: its haystack sessions plus that question.

    Evidence: turns with has_answer == true (turn level) and
    answer_session_ids (session level). Abstention questions (question_id
    ending in '_abs') have no evidence and are kept but not scored.
    """
    data = json.loads(Path(path).read_text())
    episodes = []
    for inst in data:
        qid = str(inst["question_id"])
        session_ids = [str(s) for s in inst["haystack_session_ids"]]
        dates = inst.get("haystack_dates") or [None] * len(session_ids)
        turns: list[Turn] = []
        evidence_turns: set[str] = set()
        for sid, raw_date, session in zip(session_ids, dates, inst["haystack_sessions"], strict=True):
            base = parse_longmemeval_date(raw_date)
            for i, t in enumerate(session):
                key = f"{sid}#{i}"
                if t.get("has_answer"):
                    evidence_turns.add(key)
                if t.get("role") not in roles:
                    continue
                turns.append(Turn(
                    key=key, session=sid, speaker=t.get("role", ""),
                    text=t.get("content", ""),
                    when=base + timedelta(seconds=i) if base else None,
                ))
        question = Question(
            qid=qid,
            text=inst["question"],
            category=str(inst.get("question_type", "")) + ("_abs" if qid.endswith("_abs") else ""),
            evidence_turns=set() if qid.endswith("_abs") else evidence_turns,
            evidence_sessions=set() if qid.endswith("_abs") else {
                str(s) for s in inst.get("answer_session_ids", [])
            },
        )
        episodes.append(Episode(
            eid=qid, turns=turns, questions=[question],
            now=parse_longmemeval_date(inst.get("question_date")),
        ))
    return episodes


# --- LoCoMo -------------------------------------------------------------------

_LOCOMO_FORMATS = ("%I:%M %p on %d %B, %Y", "%I:%M %p on %d %b, %Y", "%I:%M %p on %B %d, %Y")
_DIA_ID = re.compile(r"D\d+:\d+")


def parse_locomo_date(raw: str | None) -> datetime | None:
    """'7:30 pm on 20 January, 2024' -> datetime. None when it doesn't parse."""
    if not raw:
        return None
    text = " ".join(raw.replace(".", "").split())
    for fmt in _LOCOMO_FORMATS:
        try:
            return datetime.strptime(text, fmt)
        except ValueError:
            continue
    return None


def _locomo_text(t: dict) -> str:
    text = t.get("text", "")
    if t.get("blip_caption"):
        text = f"{text} [shares an image: {t['blip_caption']}]".strip()
    return text


def load_locomo(path: str | Path) -> list[Episode]:
    """One episode per conversation, with all of its questions.

    Turn keys are the dataset's dia_ids ('D3:7': session 3, turn 7).
    Evidence lists dia_ids; a few entries in the public file pack several ids
    into one string, so ids are extracted with a pattern.
    """
    data = json.loads(Path(path).read_text())
    episodes = []
    for sample in data:
        conv = sample["conversation"]
        n_sessions = sorted(
            int(k.split("_")[1]) for k in conv
            if re.fullmatch(r"session_\d+", k)
        )
        turns: list[Turn] = []
        last = None
        for n in n_sessions:
            when = parse_locomo_date(conv.get(f"session_{n}_date_time"))
            if when:
                last = when if last is None or when > last else last
            for i, t in enumerate(conv[f"session_{n}"]):
                turns.append(Turn(
                    key=str(t.get("dia_id") or f"D{n}:{i + 1}"),
                    session=f"session_{n}",
                    speaker=t.get("speaker", ""),
                    text=_locomo_text(t),
                    when=when + timedelta(seconds=i) if when else None,
                ))
        questions = []
        for j, qa in enumerate(sample.get("qa", [])):
            ids = set(_DIA_ID.findall(" ".join(str(e) for e in qa.get("evidence", []))))
            questions.append(Question(
                qid=f"{sample.get('sample_id', len(episodes))}:{j}",
                text=qa["question"],
                category=str(qa.get("category", "")),
                evidence_turns=ids,
                evidence_sessions={f"session_{e.split(':')[0][1:]}" for e in ids},
            ))
        episodes.append(Episode(
            eid=str(sample.get("sample_id", len(episodes))),
            turns=turns, questions=questions,
            # No question dates in LoCoMo: questions are asked a day after
            # the last session.
            now=last + timedelta(days=1) if last else None,
        ))
    return episodes


LOADERS = {
    "longmemeval": load_longmemeval,
    "locomo": load_locomo,
}

FIXTURES = Path(__file__).parent / "fixtures"
SYNTHETIC = {
    "longmemeval": FIXTURES / "synthetic_longmemeval.json",
    "locomo": FIXTURES / "synthetic_locomo.json",
}
