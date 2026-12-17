"""Turns, questions, answer latency, pauses, fillers, repeats, self-corrections, cut-offs and pace."""

from __future__ import annotations

import re

import numpy as np

FILLERS = {"um", "umm", "uh", "uhh", "uhm", "erm", "er", "hmm", "mm"}
CORRECTION_MARKERS = {"no", "sorry", "wait", "actually"}
CORRECTION_PHRASES = [("i", "mean"), ("let", "me", "rephrase")]
LONG_PAUSE = 0.7

NEUTRAL_PATTERNS = [
    r"\bwhat('?s| is) your (full )?name\b", r"\bhow old\b", r"\bwhere (do|did) you (live|grow up|work)\b",
    r"\bwhere are you from\b", r"\bwhat (day|time|month|year) is it\b", r"\bwhat do you do\b",
    r"\b(is|are) you (sitting|in) \b", r"\bspell\b", r"\bfavou?rite\b", r"\bwhat colou?r\b",
    r"\bwhat'?s the weather\b", r"\bhow many (brothers|sisters|siblings|kids|children)\b",
]


def norm(word: str) -> str:
    return re.sub(r"[^\w']", "", word.lower())


def build_turns(words: list[dict], gap: float = 2.0) -> list[dict]:
    """Consecutive words of one speaker, split when the speaker changes or a gap exceeds `gap`."""
    turns: list[dict] = []
    for i, w in enumerate(words):
        spk = w.get("speaker")
        if turns and turns[-1]["speaker"] == spk and w["start"] - turns[-1]["end"] <= gap:
            turns[-1]["end"] = w["end"]
            turns[-1]["word_idx"].append(i)
        else:
            turns.append({"speaker": spk, "start": w["start"], "end": w["end"], "word_idx": [i]})
    return turns


def draft_question_kind(text: str) -> str:
    t = text.lower()
    return "neutral" if any(re.search(p, t) for p in NEUTRAL_PATTERNS) else "critical"


def first_sound(t: np.ndarray, sounding: np.ndarray, after: float, until: float, hold: float = 0.05) -> float | None:
    """First time after `after` where sound above the noise floor holds for `hold` seconds."""
    dt = float(t[1] - t[0])
    need = max(1, int(round(hold / dt)))
    idx = np.flatnonzero((t >= after) & (t < until))
    run = 0
    for i in idx:
        run = run + 1 if sounding[i] else 0
        if run >= need:
            return float(t[i - need + 1])
    return None


def pairs_question_answer(turns: list[dict], subject: str, asker: str) -> list[dict]:
    """Each asker turn followed by subject speech before the next asker turn is one question."""
    qa = []
    for k, tr in enumerate(turns):
        if tr["speaker"] != asker:
            continue
        nxt = next((j for j in range(k + 1, len(turns)) if turns[j]["speaker"] == asker), len(turns))
        ans = [turns[j] for j in range(k + 1, nxt) if turns[j]["speaker"] == subject]
        if not ans:
            continue
        qa.append({"q_start": tr["start"], "q_end": tr["end"], "q_word_idx": tr["word_idx"],
                   "a_start": ans[0]["start"], "a_end": ans[-1]["end"],
                   "a_word_idx": [i for a in ans for i in a["word_idx"]],
                   "next_start": turns[nxt]["start"] if nxt < len(turns) else None})
    return qa


def disfluencies(words: list[dict], idx: list[int]) -> list[dict]:
    """Fillers, long pauses, repeated words, self-corrections and cut-off phrases inside one answer.
    Each event quotes only the words the transcript holds."""
    ev = []
    ws = [words[i] for i in idx]
    toks = [norm(w["w"]) for w in ws]
    for k, w in enumerate(ws):
        tok = toks[k]
        if tok in FILLERS:
            ev.append({"type": "filler", "start": w["start"], "end": w["end"], "quote": w["w"]})
        if k > 0:
            gap = w["start"] - ws[k - 1]["end"]
            if gap > LONG_PAUSE:
                ev.append({"type": "pause", "start": ws[k - 1]["end"], "end": w["start"], "seconds": round(gap, 2)})
            if tok and tok == toks[k - 1] and tok not in FILLERS:
                ev.append({"type": "repeat", "start": ws[k - 1]["start"], "end": w["end"],
                           "quote": f"{ws[k - 1]['w']} {w['w']}"})
        if raw_cut(w["w"]):
            ev.append({"type": "cutoff", "start": w["start"], "end": w["end"], "quote": w["w"]})
        if 0 < k < len(ws) - 1 and tok in CORRECTION_MARKERS:
            # "I make... no, I made": a marker after a hesitation, followed by a restart of the phrase
            prev_gap = w["start"] - ws[k - 1]["end"]
            restart = toks[k + 1] in toks[max(0, k - 4): k]
            if prev_gap > 0.2 or restart or w["w"].strip().endswith(","):
                if restart or ws[k - 1]["w"].strip().endswith(("...", "-", "—", ",")):
                    ev.append({"type": "self_correction", "start": ws[k - 1]["start"], "end": ws[k + 1]["end"],
                               "quote": " ".join(x["w"] for x in ws[k - 1:k + 2])})
        for phrase in CORRECTION_PHRASES:
            n = len(phrase)
            if k >= 1 and tuple(toks[k:k + n]) == phrase and k + n < len(ws):
                ev.append({"type": "self_correction", "start": ws[k - 1]["start"], "end": ws[k + n - 1]["end"],
                           "quote": " ".join(x["w"] for x in ws[k - 1:k + n])})
    return ev


def raw_cut(word: str) -> bool:
    """Whisper writes a word cut off mid-way with a trailing hyphen or dash."""
    s = word.strip()
    return len(s) > 1 and s.endswith(("-", "—", "–")) and not s.endswith("--")


def pace(words: list[dict], idx: list[int]) -> float | None:
    ws = [words[i] for i in idx if norm(words[i]["w"]) not in FILLERS]
    if len(ws) < 3:
        return None
    span = ws[-1]["end"] - ws[0]["start"]
    return round(len(ws) / span, 3) if span > 0 else None
