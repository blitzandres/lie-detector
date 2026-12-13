"""Backtest the engine's linguistic cues on real lies: the Diplomacy deception dataset.

Peskov et al., "It Takes Two to Lie: One to Lie, and One to Listen" (ACL 2020). Players of the
board game Diplomacy marked each message they sent as truthful or a lie, at the moment they
sent it. 17,289 messages, about 5% lies, 12 games. Licensed CC BY 4.0
(https://creativecommons.org/licenses/by/4.0/), data from
https://github.com/DenisPeskov/2020_acl_diplomacy. Text only, so it tests one family: the
seven linguistic cues the overlay computes from the live transcript.

How a message is scored, as the overlay would:
  1. each linguistic cue's ``measure`` runs on the message text (5 words minimum);
  2. the cue is normalised against the same player's *earlier* messages in that game (median /
     MAD, at least 5 earlier messages), the way the rolling baseline sees only the past;
  3. cues at z >= 2 become CueEvents with the engine's weights and go through the engine's
     own ``fuse_by_family``; the linguistic family's vote and posterior are the outputs.

Reported: hit rate on lies and false-alarm rate on truths for the family vote, AUC of the
posterior and of every single cue, a remove-one-cue ranking, and a learned combination of
the same seven cues fitted with whole games held out. Every interval resamples whole players
(game, country), so one chatty player cannot carry a result.
"""
from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from backtest import metrics
from backtest.common import DEFAULT_DATA_DIR, download, git_rev, pct, write_json

REPO_URL = "https://raw.githubusercontent.com/DenisPeskov/2020_acl_diplomacy/master/"
SPLITS = ("train", "validation", "test")
MIN_HISTORY = 5   # the rolling baseline needs 5 samples before it scores (RollingBaseline)
Z_FIRE = 2.0      # CueDetector.DEFAULT_Z_THRESHOLD

# Published test-set results (paper, Figure 5): F1 on the lie class.
PUBLISHED = {
    "human receivers (lie F1, test set)": 0.225,
    "best model in the paper, Context LSTM+Power (lie F1, test set)": 0.270,
    "note": "Read from the paper's Figure 5; lies are under 5% of messages, so lie F1 is "
            "the paper's headline measure.",
}


def fetch(data_dir: Path) -> Path:
    root = data_dir / "diplomacy"
    for split in SPLITS:
        download(f"{REPO_URL}data/{split}.jsonl", root / f"{split}.jsonl")
    download(f"{REPO_URL}LICENSE", root / "LICENSE")
    return root


def load_messages(root: Path) -> list[dict]:
    """One row per message with a truth label, de-duplicated by (game, absolute index).

    Each conversation appears once per pair, so a message is listed once.
    """
    seen, rows = set(), []
    for split in SPLITS:
        for line in (root / f"{split}.jsonl").read_text().splitlines():
            conv = json.loads(line)
            for i, text in enumerate(conv["messages"]):
                lab = conv["sender_labels"][i]
                if lab not in (True, False):
                    continue
                key = (conv["game_id"], conv["absolute_message_index"][i])
                if key in seen:
                    continue
                seen.add(key)
                rows.append({"game": int(conv["game_id"]), "speaker": conv["speakers"][i],
                             "index": int(conv["absolute_message_index"][i]), "text": text,
                             "lie": not lab, "split": split})
    rows.sort(key=lambda r: (r["game"], r["index"]))
    return rows


def _detectors():
    from blitz_overlay.cues.linguistic import LINGUISTIC_DETECTORS

    return [cls() for cls in LINGUISTIC_DETECTORS]


class _Frame:
    """The two fields the linguistic cues read from a FeatureFrame."""

    def __init__(self, text: str):
        self.transcript = {"text": text}
        self.confidence = 1.0


def _robust_z(value: float, history: list[float]) -> float:
    """``core.calibration`` robust z: (x - median) / (1.4826 MAD); flat history -> x - median."""
    h = np.asarray(history, dtype=float)
    med = float(np.median(h))
    mad = float(np.median(np.abs(h - med)))
    return (value - med) if mad == 0 else (value - med) / (1.4826 * mad)


def score_messages(rows: list[dict]) -> tuple[list[str], np.ndarray, np.ndarray, list[dict]]:
    """Run the engine's cues on every message. Returns (cue_ids, raw, z, events_per_message).

    raw and z are (n_messages, n_cues) with NaN where a cue could not score.
    """
    from core.schemas.cue_event import CueEvent, Phase

    dets = _detectors()
    ids = [d.cue_id for d in dets]
    raw = np.full((len(rows), len(dets)), np.nan)
    z = np.full_like(raw, np.nan)
    history: dict[tuple, list[list[float]]] = defaultdict(lambda: [[] for _ in dets])
    events: list[list] = []
    for i, r in enumerate(rows):
        fr = _Frame(r["text"])
        hist = history[(r["game"], r["speaker"])]
        evs = []
        for j, d in enumerate(dets):
            v = d.measure(fr)
            if v is None:
                continue
            raw[i, j] = v
            if len(hist[j]) >= MIN_HISTORY:
                zz = _robust_z(v, hist[j]) * d.direction
                z[i, j] = zz
                if zz >= Z_FIRE:
                    evs.append(CueEvent(
                        cue_id=d.cue_id, modality=d.modality, timestamp_ms=r["index"],
                        phase=Phase.RESPONSE, raw_value=v, z_score=zz, llr=0.0,
                        quality=d.quality(fr), question_id="diplomacy", region=d.region,
                        effect_size_d=d.effect_size_d, reliability_tier=d.reliability_tier))
            hist[j].append(v)
        events.append(evs)
    return ids, raw, z, events


def engine_outputs(events: list[list], drop: str | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Linguistic posterior and family vote per message from the engine's own fusion."""
    from core.fusion.bayesian_fusion import fuse_by_family

    post = np.empty(len(events))
    vote = np.zeros(len(events), dtype=bool)
    for i, evs in enumerate(events):
        if drop is not None:
            evs = [e for e in evs if e.cue_id != drop]
        f = fuse_by_family(evs)
        post[i] = f["posterior"]
        vote[i] = bool(f["family_votes"].get("linguistic", False))
    return post, vote


def _auc_ci(y, s, groups, n_boot=1000):
    auc = metrics.roc_auc(y, s)
    lo, hi = metrics.bootstrap_ci(metrics.roc_auc, y, s, groups=groups, n_boot=n_boot)
    return {"auc": auc, "ci95": [lo, hi]}


def _rate_ci(flags, groups, n_boot=1000):
    flags = np.asarray(flags, dtype=float)
    if len(flags) == 0:
        return {"rate": None, "ci95": [None, None]}
    lo, hi = metrics.bootstrap_ci(np.mean, flags, groups=groups, n_boot=n_boot)
    return {"rate": float(flags.mean()), "ci95": [lo, hi]}


def _logistic_fit(X: np.ndarray, y: np.ndarray, l2: float = 1.0, iters: int = 50) -> np.ndarray:
    """L2-regularised logistic regression by Newton's method, class-balanced weights."""
    Xb = np.hstack([X, np.ones((len(X), 1))])
    w = np.zeros(Xb.shape[1])
    cw = np.where(y == 1, 0.5 / max(1, y.sum()), 0.5 / max(1, (1 - y).sum())) * len(y)
    reg = l2 * np.eye(Xb.shape[1])
    reg[-1, -1] = 0.0
    for _ in range(iters):
        p = 1 / (1 + np.exp(-np.clip(Xb @ w, -30, 30)))
        g = Xb.T @ (cw * (p - y)) + reg @ w
        h = (Xb * (cw * p * (1 - p))[:, None]).T @ Xb + reg
        step = np.linalg.solve(h, g)
        w -= step
        if np.abs(step).max() < 1e-8:
            break
    return w


def _design(raw: np.ndarray, z: np.ndarray) -> np.ndarray:
    """Features for the learned combination: person-relative z (clipped) plus raw values."""
    zc = np.nan_to_num(np.clip(z, -6, 6), nan=0.0)
    r = np.nan_to_num(raw, nan=0.0)
    return np.hstack([zc, r, np.isnan(z).astype(float)])


def learned_game_held_out(raw, z, y, games) -> np.ndarray:
    """Leave-one-game-out predicted lie probability for every message."""
    X = _design(raw, z)
    out = np.empty(len(y))
    for g in np.unique(games):
        tr, te = games != g, games == g
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-9
        w = _logistic_fit((X[tr] - mu) / sd, y[tr])
        Xt = np.hstack([(X[te] - mu) / sd, np.ones((te.sum(), 1))])
        out[te] = 1 / (1 + np.exp(-np.clip(Xt @ w, -30, 30)))
    return out


def _lie_f1(y, pred) -> float:
    tp = int(((y == 1) & (pred == 1)).sum())
    fp = int(((y == 0) & (pred == 1)).sum())
    fn = int(((y == 1) & (pred == 0)).sum())
    return 2 * tp / (2 * tp + fp + fn) if tp else 0.0


def evaluate(rows: list[dict], n_boot: int = 1000) -> dict:
    ids, raw, z, events = score_messages(rows)
    y = np.array([r["lie"] for r in rows], dtype=int)
    people = np.array([f"{r['game']}:{r['speaker']}" for r in rows])
    games = np.array([r["game"] for r in rows])
    scored = ~np.all(np.isnan(z), axis=1)   # at least one cue had a personal baseline

    post, vote = engine_outputs(events)
    ys, ps, vs, gs = y[scored], post[scored], vote[scored], people[scored]
    report: dict = {
        "messages": int(len(rows)), "lies": int(y.sum()), "players": int(len(np.unique(people))),
        "games": int(len(np.unique(games))),
        "messages_scored": int(scored.sum()), "lies_scored": int(ys.sum()),
        "unscored_reason": "under 5 words, or the player had fewer than 5 earlier scorable messages",
    }
    report["engine"] = {
        "family_vote_on_lies": _rate_ci(vs[ys == 1], gs[ys == 1], n_boot),
        "family_vote_on_truths": _rate_ci(vs[ys == 0], gs[ys == 0], n_boot),
        "posterior_auc": _auc_ci(ys, ps, gs, n_boot),
        "lie_f1_family_vote": _lie_f1(ys, vs.astype(int)),
        "lie_f1_family_vote_test_split": _lie_f1(
            ys[np.array([r["split"] == "test" for r in rows])[scored]],
            vs[np.array([r["split"] == "test" for r in rows])[scored]].astype(int)),
    }
    cues = {}
    for j, cid in enumerate(ids):
        ok = scored & ~np.isnan(z[:, j])
        # AUC > 0.5: the cue rises on lies in the direction the engine reads it (helps);
        # AUC < 0.5: it rises on truths (hurts).
        a = _auc_ci(y[ok], z[ok, j], people[ok], n_boot)
        p2, v2 = engine_outputs([events[i] for i in np.flatnonzero(scored)], drop=cid)
        cues[cid] = {
            "auc_alone": a["auc"], "auc_alone_ci95": a["ci95"],
            "fires_on_lies": float((z[ok, j][y[ok] == 1] >= Z_FIRE).mean()) if (y[ok] == 1).any() else None,
            "fires_on_truths": float((z[ok, j][y[ok] == 0] >= Z_FIRE).mean()),
            "posterior_auc_without_it": metrics.roc_auc(ys, p2),
            "vote_on_lies_without_it": float(v2[ys == 1].mean()),
            "vote_on_truths_without_it": float(v2[ys == 0].mean()),
        }
    report["cues"] = dict(sorted(cues.items(), key=lambda kv: -kv[1]["auc_alone"]))

    lp = learned_game_held_out(raw[scored], z[scored], ys, games[scored])
    thr = np.quantile(lp, 1 - ys.mean())  # flag as many messages as there are lies
    report["learned_same_cues_game_held_out"] = {
        "auc": _auc_ci(ys, lp, gs, n_boot),
        "lie_f1_at_base_rate": _lie_f1(ys, (lp >= thr).astype(int)),
        "note": "Logistic regression on the same seven cues (person-relative z and raw value), "
                "each game scored by a model that never saw it.",
    }
    # Reference point: how far message length alone goes (longer messages are likelier lies).
    words = np.array([len(r["text"].split()) for r in rows], dtype=float)[scored]
    report["reference_word_count_alone"] = _auc_ci(ys, words, gs, n_boot)
    report["published"] = PUBLISHED
    return report


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    ap.add_argument("--out", type=Path, default=Path("backtest_results/diplomacy"))
    ap.add_argument("--boot", type=int, default=1000)
    args = ap.parse_args(argv)
    t0 = time.time()
    root = fetch(args.data_dir.expanduser())
    rows = load_messages(root)
    rep = evaluate(rows, n_boot=args.boot)
    rep["dataset"] = "Diplomacy (Peskov et al., ACL 2020), CC BY 4.0"
    rep["engine_commit"] = git_rev(Path(__file__).resolve().parents[1])
    rep["runtime_s"] = round(time.time() - t0, 1)
    write_json(args.out / "summary.json", rep)
    e = rep["engine"]
    print(f"{rep['messages_scored']} of {rep['messages']} messages scored "
          f"({rep['lies_scored']} lies, {rep['players']} players)")
    print(f"linguistic family votes on lies {pct(e['family_vote_on_lies']['rate'])}, "
          f"on truths {pct(e['family_vote_on_truths']['rate'])}; posterior AUC "
          f"{e['posterior_auc']['auc']:.3f} {e['posterior_auc']['ci95']}")
    for cid, c in rep["cues"].items():
        print(f"  {cid:40s} AUC {c['auc_alone']:.3f} {np.round(c['auc_alone_ci95'], 3)}")
    lr = rep["learned_same_cues_game_held_out"]
    print(f"learned, games held out: AUC {lr['auc']['auc']:.3f} {lr['auc']['ci95']}, "
          f"lie F1 {lr['lie_f1_at_base_rate']:.3f}")
    print(f"Wrote {args.out}/summary.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
