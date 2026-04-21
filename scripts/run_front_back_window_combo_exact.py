from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.dlt_back.clean import attach_rule_versions, normalize_back_draw_rows  # noqa: E402
from src.dlt_back.generate.exhaustive_single import (  # noqa: E402
    EPS,
    _has_tail_digit_run,
    _tail_digit_mask,
    all_front_space_numbers,
    build_exhaustive_single_ticket,
    build_front_valid_mask,
    front_tail_masks,
    static_front_valid_mask,
)
from src.dlt_back.generate.hard_exclusions import least_frequent_back_pair  # noqa: E402
from src.dlt_back.generate.topk_pairs import ALL_BACK_PAIRS  # noqa: E402
from src.dlt_back.io import file_sha256, load_clean_rows, resolve_source_file  # noqa: E402
from src.dlt_back.metrics.prize import (  # noqa: E402
    PRIZE_LEVEL_LABELS,
    RULE_FIXED_PAYOUT_FALLBACKS,
    RULE_TIER6_MAPPING,
    RULE_TIER7_MAPPING,
    RULE_TIER8_MAPPING,
    RULE_TIER9_MAPPING,
    resolve_prize_rule_mode,
)
from src.dlt_back.models.front_dirichlet import predict_front_dirichlet  # noqa: E402
from src.dlt_back.models.pair_dirichlet import predict_pair_dirichlet  # noqa: E402
from src.dlt_back.types import FrontPrediction, ModelPrediction  # noqa: E402
from src.utils import AppConfig, PathManager, setup_logging  # noqa: E402


WINDOWS = (
    {"key": "week", "kind": "days", "value": 7, "weight": 1.8, "label": "前一周"},
    {"key": "half_year", "kind": "days", "value": 183, "weight": 1.0, "label": "前半年"},
    {"key": "year", "kind": "days", "value": 365, "weight": 0.35, "label": "前一年"},
    {"key": "draw4", "kind": "draws", "value": 4, "weight": 1.0, "label": "前4期"},
    {"key": "draw52", "kind": "draws", "value": 52, "weight": 1.0, "label": "前52期"},
    {"key": "draw59", "kind": "draws", "value": 59, "weight": 1.0, "label": "前59期"},
    {"key": "draw58", "kind": "draws", "value": 58, "weight": 1.0, "label": "前58期"},
    {"key": "draw57", "kind": "draws", "value": 57, "weight": 1.0, "label": "前57期"},
    {"key": "draw53", "kind": "draws", "value": 53, "weight": 1.0, "label": "前53期"},
    {"key": "draw56", "kind": "draws", "value": 56, "weight": 1.0, "label": "前56期"},
    {"key": "draw54", "kind": "draws", "value": 54, "weight": 1.0, "label": "前54期"},
    {"key": "draw55", "kind": "draws", "value": 55, "weight": 1.0, "label": "前55期"},
    {"key": "draw44", "kind": "draws", "value": 44, "weight": 1.0, "label": "前44期"},
)
WINDOW_KEYS = tuple(item["key"] for item in WINDOWS)
WINDOW_MAP = {item["key"]: dict(item) for item in WINDOWS}
WINDOW_WEIGHTS = np.array([float(item["weight"]) for item in WINDOWS], dtype=np.float32)
PAIR_ARRAY = np.array(ALL_BACK_PAIRS, dtype=np.int16)
PAIR_INDEX = {pair: idx for idx, pair in enumerate(ALL_BACK_PAIRS)}
HIGH = ("5+2", "5+1", "5+0", "4+2", "4+1")
CTX: dict[str, object] = {}


def d(s: str) -> date:
    return date.fromisoformat(str(s))


def hist_days(draw_dates: list[date], cur: int, days: int, anchor: date | None = None) -> list[int]:
    now = anchor or draw_dates[cur]
    return [i for i in range(cur) if 0 < (now - draw_dates[i]).days <= int(days)]


def hist_draws(cur: int, cnt: int) -> list[int]:
    return list(range(max(0, int(cur) - int(cnt)), int(cur)))


def next_date(last_draw: date) -> date:
    wd = last_draw.weekday()
    if wd == 0:
        return last_draw + timedelta(days=2)
    if wd == 2:
        return last_draw + timedelta(days=3)
    if wd == 5:
        return last_draw + timedelta(days=2)
    return last_draw + timedelta(days=2)


def prize_tables(draw) -> tuple[np.ndarray, np.ndarray]:
    mode = resolve_prize_rule_mode(draw)
    mapping = RULE_TIER7_MAPPING if mode == "tier7" else RULE_TIER6_MAPPING if mode == "tier6" else RULE_TIER8_MAPPING if mode == "tier8" else RULE_TIER9_MAPPING
    fallback = RULE_FIXED_PAYOUT_FALLBACKS.get(mode, {})
    levels = np.zeros((6, 3), dtype=np.int8)
    payouts = np.zeros((6, 3), dtype=np.float32)
    for fh in range(6):
        for bh in range(3):
            lv = mapping.get(f"{fh}+{bh}")
            if lv:
                levels[fh, bh] = int(lv)
                payouts[fh, bh] = float(draw.prize_basic_payouts.get(lv, fallback.get(lv, 0.0)) or 0.0)
    return levels, payouts


def combo_catalog() -> tuple[list[dict[str, object]], np.ndarray]:
    combos, mats = [], []
    for mask in range(1, 1 << len(WINDOW_KEYS)):
        keys = [WINDOW_KEYS[i] for i in range(len(WINDOW_KEYS)) if mask & (1 << i)]
        sel = np.array([1.0 if key in keys else 0.0 for key in WINDOW_KEYS], dtype=np.float32) * WINDOW_WEIGHTS
        combos.append({"combo_id": f"combo_{mask:04d}", "combo_name": "+".join(keys), "window_keys": keys, "window_labels": [WINDOW_MAP[k]["label"] for k in keys]})
        mats.append(sel)
    return combos, np.stack(mats, axis=0)


def cache_digest(source_hash: str, latest_issue: str, ps: str, pe: str, pair_cfg: dict, front_cfg: dict) -> str:
    payload = {"source_hash": source_hash, "latest_issue": latest_issue, "period_start": ps, "period_end": pe, "pair": pair_cfg, "front": front_cfg, "windows": WINDOWS}
    return hashlib.sha256(json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()[:16]


def build_cache(draws, draw_dates, pair_cfg, front_cfg, ps: date, pe: date, cache_path: Path):
    if cache_path.exists():
        z = np.load(cache_path, allow_pickle=False)
        return {k: z[k] for k in z.files}
    idxs = [i for i, dd in enumerate(draw_dates) if ps <= dd <= pe]
    n, w = len(idxs), len(WINDOWS)
    fw = np.zeros((n, w, 35), dtype=np.float32)
    bw = np.zeros((n, w, 66), dtype=np.float32)
    tf = np.zeros((n, 5), dtype=np.int16)
    tb = np.zeros((n, 2), dtype=np.int16)
    ex = np.full(n, -1, dtype=np.int16)
    lv = np.zeros((n, 6, 3), dtype=np.int8)
    po = np.zeros((n, 6, 3), dtype=np.float32)
    ids = np.empty(n, dtype="<U16")
    dates = np.empty(n, dtype="<U10")
    modes = np.empty(n, dtype="<U8")
    for r, di in enumerate(idxs):
        draw = draws[di]
        tf[r], tb[r] = np.array(draw.front_numbers, dtype=np.int16), np.array(draw.back_numbers, dtype=np.int16)
        ids[r], dates[r], modes[r] = str(draw.issue_id), str(draw.draw_date), str(resolve_prize_rule_mode(draw))
        lv[r], po[r] = prize_tables(draw)
        hp_all = [draws[i].back_numbers for i in range(di)]
        ex_pair = least_frequent_back_pair(hp_all)
        if ex_pair is not None:
            ex[r] = int(PAIR_INDEX[ex_pair])
        for wi, wd in enumerate(WINDOWS):
            idx = hist_days(draw_dates, di, wd["value"]) if wd["kind"] == "days" else hist_draws(di, wd["value"])
            hp = [draws[i].back_numbers for i in idx]
            hf = [draws[i].front_numbers for i in idx if len(draws[i].front_numbers) == 5]
            bp = predict_pair_dirichlet(hp, window=max(1, len(hp)), decay=float(pair_cfg.get("decay", 0.01)), gamma=float(pair_cfg.get("gamma", 1.0)), topk=66, recency_layers=None)
            fp = predict_front_dirichlet(hf, window=max(1, len(hf)), decay=float(front_cfg.get("decay", 0.01)), alpha=float(front_cfg.get("alpha", 1.0)), gap_beta=0.0, number_pool_size=int(front_cfg.get("number_pool_size", 8)), topk=1, recency_layers=None, include_history_fronts=False)
            for pj, pair in enumerate(ALL_BACK_PAIRS):
                bw[r, wi, pj] = float(bp.pair_scores.get(pair, 0.0))
            for num in range(1, 36):
                fw[r, wi, num - 1] = float(fp.number_scores.get(num, 0.0))
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache_path, front_window_scores=fw, pair_window_scores=bw, truth_fronts=tf, truth_backs=tb, excluded_pair_indices=ex, prize_level_tables=lv, payout_tables=po, issue_ids=ids, draw_date_strs=dates, prize_rule_modes=modes)
    z = np.load(cache_path, allow_pickle=False)
    return {k: z[k] for k in z.files}


def init_selector():
    mask = static_front_valid_mask()
    fronts = all_front_space_numbers()[mask]
    tails = front_tail_masks()[mask]
    ranks = np.flatnonzero(mask).astype(np.int32) + 1
    order = np.argsort(tails, kind="stable")
    fronts, tails, ranks = fronts[order], tails[order], ranks[order]
    uniq, starts, counts = np.unique(tails, return_index=True, return_counts=True)
    pair_tails = np.array([_tail_digit_mask(pair) for pair in ALL_BACK_PAIRS], dtype=np.uint16)
    uniq_pair = np.unique(pair_tails)
    pair_rows = np.array([int(np.searchsorted(uniq_pair, x)) for x in pair_tails.tolist()], dtype=np.int16)
    compat = [np.array([i for i, fm in enumerate(uniq.tolist()) if _has_tail_digit_run(int(fm) | int(pm))], dtype=np.int32) for pm in uniq_pair.tolist()]
    return {"fronts": fronts, "ranks": ranks, "starts": starts.astype(np.int32), "ends": (starts + counts).astype(np.int32), "pair_rows": pair_rows, "compat": compat}


def norm_rows(mat: np.ndarray, excluded: np.ndarray | None = None) -> np.ndarray:
    x = np.maximum(mat.astype(np.float32, copy=True), 0.0)
    if excluded is not None:
        rows = np.arange(x.shape[0], dtype=np.int64)
        good = excluded >= 0
        x[rows[good], excluded[good].astype(np.int64)] = 0.0
    sums = x.sum(axis=1, keepdims=True)
    zero = sums[:, 0] <= 0
    if np.any(zero):
        x[zero] = 1.0
        if excluded is not None:
            rows = np.arange(x.shape[0], dtype=np.int64)[zero]
            ex = excluded[zero]
            good = ex >= 0
            x[rows[good], ex[good].astype(np.int64)] = 0.0
        sums = x.sum(axis=1, keepdims=True)
    x /= sums
    return x.astype(np.float32, copy=False)


def choose(front_scores: np.ndarray, pair_scores: np.ndarray, excluded_pair: int, back_weight: float):
    st = CTX["selector"]
    fronts, ranks, starts, ends, pair_rows, compat = st["fronts"], st["ranks"], st["starts"], st["ends"], st["pair_rows"], st["compat"]
    s = np.maximum(front_scores.astype(np.float32, copy=False), np.float32(EPS))
    flog = np.log(s[fronts[:, 0] - 1]) + np.log(s[fronts[:, 1] - 1]) + np.log(s[fronts[:, 2] - 1]) + np.log(s[fronts[:, 3] - 1]) + np.log(s[fronts[:, 4] - 1])
    gbest = np.maximum.reduceat(flog, starts)
    gidx = np.empty(len(starts), dtype=np.int32)
    for gi, (a, b) in enumerate(zip(starts.tolist(), ends.tolist())):
        gidx[gi] = int(a + int(np.argmax(flog[a:b])))
    pbest = np.empty(len(compat), dtype=np.float32)
    pfront = np.empty(len(compat), dtype=np.int32)
    for mi, gids in enumerate(compat):
        off = int(np.argmax(gbest[gids]))
        gi = int(gids[off])
        pbest[mi], pfront[mi] = float(gbest[gi]), int(gidx[gi])
    ps = np.maximum(pair_scores.astype(np.float32, copy=False), 0.0)
    if 0 <= int(excluded_pair) < len(ps):
        ps = ps.copy()
        ps[int(excluded_pair)] = 0.0
    plog = np.full(len(ps), -np.inf, dtype=np.float32)
    pos = ps > 0.0
    plog[pos] = np.log(ps[pos])
    total = pbest[pair_rows] + float(back_weight) * plog
    bi = int(np.argmax(total))
    fi = int(pfront[int(pair_rows[bi])])
    return fi, bi, float(total[bi]), float(flog[fi]), float(ps[bi]), int(ranks[fi])


def summarize(combo: dict, rows: list[dict], back_weight: float) -> dict:
    tp = wt = ip = 0
    pr, at = {}, {}
    best = None
    tb = tf = bf = pri = sumb = 0.0
    for r in rows:
        fh, bh = int(r["front_hits"]), int(r["back_hits"])
        atomic = f"{fh}+{bh}"
        at[atomic] = at.get(atomic, 0) + 1
        ticket_profit = float(r["ticket_profit"])
        tp += ticket_profit
        tb += bh
        bf += float(bh == 2)
        tf += fh
        pri += fh + back_weight * bh
        sumb += fh + back_weight * bh
        lv = r["prize_level"]
        if lv:
            name = PRIZE_LEVEL_LABELS.get(str(lv), str(lv))
            pr[name] = pr.get(name, 0) + 1
            wt += 1
            ip += 1
        if best is None or ticket_profit > float(best["ticket_profit"]):
            best = {"issue_id": str(r["issue_id"]), "draw_date": str(r["draw_date"]), "ticket_profit": round(ticket_profit, 6), "ticket_revenue": round(float(r["ticket_revenue"]), 6)}
    out = {
        "combo_id": str(combo["combo_id"]),
        "combo_name": str(combo["combo_name"]),
        "window_keys": list(combo["window_keys"]),
        "window_labels": list(combo["window_labels"]),
        "survey_mode": "exact_all_combos",
        "issue_count": len(rows),
        "ticket_count": 1,
        "total_profit": round(float(tp), 6),
        "roi": round(float(tp) / max(1.0, len(rows) * 2.0), 6),
        "winning_ticket_count": int(wt),
        "issues_with_any_prize": int(ip),
        "prize_counts_named": dict(sorted(pr.items())),
        "atomic_counts": {k: int(v) for k, v in sorted(at.items())},
        "best_issue": best,
        "total_back_atomic_hit_count": round(tb, 6),
        "total_back_full_hit_count": round(bf, 6),
        "issues_with_back_full_cover": round(bf, 6),
        "total_front_hit_count": round(tf, 6),
        "total_priority_score": round(pri, 6),
        "sum_best_ticket_priority_score": round(sumb, 6),
        "avg_front_hits_per_issue": round(tf / max(1, len(rows)), 6),
        "avg_back_atomic_hits_per_issue": round(tb / max(1, len(rows)), 6),
        "back_full_cover_rate": round(bf / max(1, len(rows)), 6),
    }
    out["high_grade_hit_count"] = int(sum(int(out["atomic_counts"].get(a, 0)) for a in HIGH))
    return out


def combo_key(s: dict) -> tuple[float, ...]:
    ac = dict(s.get("atomic_counts", {}))
    return (
        float(ac.get("5+2", 0)),
        float(ac.get("5+1", 0)),
        float(ac.get("5+0", 0)),
        float(ac.get("4+2", 0)),
        float(ac.get("4+1", 0)),
        float(s.get("total_profit", 0.0)),
        float(s.get("winning_ticket_count", 0)),
        float(s.get("issues_with_any_prize", 0)),
        float(s.get("total_priority_score", 0.0)),
        float(s.get("total_back_full_hit_count", 0.0)),
        float(s.get("total_front_hit_count", 0.0)),
    )


def init_worker(cache_path: str, back_weight: float):
    z = np.load(cache_path, allow_pickle=False)
    CTX.clear()
    CTX.update({k: z[k] for k in z.files})
    CTX["back_weight"] = float(back_weight)
    CTX["selector"] = init_selector()


def eval_combo(combo: dict, weights: np.ndarray, include_rows: bool):
    fw, bw = CTX["front_window_scores"], CTX["pair_window_scores"]
    tf, tb = CTX["truth_fronts"], CTX["truth_backs"]
    ex, lv, po = CTX["excluded_pair_indices"], CTX["prize_level_tables"], CTX["payout_tables"]
    ids, dts, modes, back_weight = CTX["issue_ids"], CTX["draw_date_strs"], CTX["prize_rule_modes"], float(CTX["back_weight"])
    cf = norm_rows(np.tensordot(fw, weights, axes=(1, 0)))
    cb = norm_rows(np.tensordot(bw, weights, axes=(1, 0)), ex)
    rows = []
    for i in range(cf.shape[0]):
        fi, bi, total, flog, bscore, frank = choose(cf[i], cb[i], int(ex[i]), back_weight)
        front, pair = CTX["selector"]["fronts"][fi], PAIR_ARRAY[bi]
        fh = int((front[0] in tf[i]) + (front[1] in tf[i]) + (front[2] in tf[i]) + (front[3] in tf[i]) + (front[4] in tf[i]))
        bh = int((pair[0] in tb[i]) + (pair[1] in tb[i]))
        level_int = int(lv[i, fh, bh])
        level = str(level_int) if level_int > 0 else None
        revenue = float(po[i, fh, bh])
        row = {"issue_id": str(ids[i]), "draw_date": str(dts[i]), "prize_rule_mode": str(modes[i]), "front_hits": fh, "back_hits": bh, "prize_level": level, "ticket_revenue": round(revenue, 6), "ticket_profit": round(revenue - 2.0, 6)}
        if include_rows:
            row.update({"truth_front": tf[i].astype(int).tolist(), "truth_back": tb[i].astype(int).tolist(), "ticket_front": front.astype(int).tolist(), "ticket_back": pair.astype(int).tolist(), "atomic": f"{fh}+{bh}", "prize_name": PRIZE_LEVEL_LABELS.get(level) if level else None, "selection_mode": "full_space_combo_exact", "ticket_selection_meta": {"front_rank": frank, "back_rank": int(bi + 1), "chosen_front_score_log": round(flog, 12), "chosen_back_score": round(bscore, 12), "chosen_total_score_log": round(total, 12)}})
        rows.append(row)
    return summarize(combo, rows, back_weight), rows if include_rows else None


def eval_chunk(task: dict) -> list[dict]:
    combos = list(task["combos"])
    mat = np.array(task["combo_matrix"], dtype=np.float32)
    return [eval_combo(combo, w, False)[0] for combo, w in zip(combos, mat)]


def build_prediction(draws, draw_dates, combo: dict, weights: np.ndarray, pair_cfg: dict, front_cfg: dict, single_cfg: dict, back_weight: float):
    nd = next_date(draw_dates[-1])
    hist_fronts = [d.front_numbers for d in draws if len(d.front_numbers) == 5]
    hist_pairs = [d.back_numbers for d in draws]
    raw_pair = {pair: 0.0 for pair in ALL_BACK_PAIRS}
    raw_front = {n: 0.0 for n in range(1, 36)}
    for weight, key in zip(weights.tolist(), WINDOW_KEYS):
        if float(weight) <= 0.0:
            continue
        wd = WINDOW_MAP[key]
        idx = hist_days(draw_dates, len(draws), wd["value"], anchor=nd) if wd["kind"] == "days" else hist_draws(len(draws), wd["value"])
        hp = [draws[i].back_numbers for i in idx]
        hf = [draws[i].front_numbers for i in idx if len(draws[i].front_numbers) == 5]
        bp = predict_pair_dirichlet(hp, window=max(1, len(hp)), decay=float(pair_cfg.get("decay", 0.01)), gamma=float(pair_cfg.get("gamma", 1.0)), topk=66, recency_layers=None)
        fp = predict_front_dirichlet(hf, window=max(1, len(hf)), decay=float(front_cfg.get("decay", 0.01)), alpha=float(front_cfg.get("alpha", 1.0)), gap_beta=0.0, number_pool_size=int(front_cfg.get("number_pool_size", 8)), topk=1, recency_layers=None, include_history_fronts=False)
        scalar = float(weight)
        for pair in ALL_BACK_PAIRS:
            raw_pair[pair] += scalar * float(bp.pair_scores.get(pair, 0.0))
        for n in range(1, 36):
            raw_front[n] += scalar * float(fp.number_scores.get(n, 0.0))
    excluded_pair = least_frequent_back_pair(hist_pairs)
    hard_excluded_pairs = [list(excluded_pair)] if excluded_pair is not None else []
    back_pred = ModelPrediction(model_name="window_combo_pair_exact", top1_pair=ALL_BACK_PAIRS[0], topk_pairs=(), number_scores={}, pair_scores={k: max(float(v), 0.0) for k, v in raw_pair.items()}, meta={"window_keys": list(combo["window_keys"]), "window_labels": list(combo["window_labels"]), "hard_excluded_pairs": hard_excluded_pairs})
    front_pred = FrontPrediction(model_name="window_combo_front_exact", top1_front=(1, 2, 3, 4, 5), topk_fronts=(), number_scores={k: max(float(v), 0.0) for k, v in raw_front.items()}, front_scores={}, meta={"window_keys": list(combo["window_keys"]), "window_labels": list(combo["window_labels"])})
    front_mask = build_front_valid_mask(hist_fronts, include_history_fronts=bool(single_cfg.get("exclude_history_fronts_in_prediction", True)))
    ticket, meta = build_exhaustive_single_ticket(front_pred, back_pred, history_fronts=hist_fronts, front_valid_mask=front_mask, back_weight=float(back_weight), require_combined_tail_digit_run=bool(single_cfg.get("require_combined_tail_digit_run", False)), include_history_fronts=bool(single_cfg.get("exclude_history_fronts_in_prediction", True)))
    latest_issue = max(int(d.issue_id) for d in draws if str(d.issue_id).isdigit())
    return {"predicted_issue_id": str(latest_issue + 1), "predicted_draw_date_estimate": nd.isoformat(), "window_keys": list(combo["window_keys"]), "window_labels": list(combo["window_labels"]), "window_defs": [dict(WINDOW_MAP[k]) for k in combo["window_keys"]], "source_latest_issue": str(latest_issue), "source_latest_draw_date": draw_dates[-1].isoformat(), "source_history_count": len(draws), "selection_mode": "full_space_combo_exact", "ticket_front": list(ticket.front_numbers), "ticket_back": list(ticket.back_numbers), "ticket_front_rank": int(ticket.front_rank), "ticket_back_rank": int(ticket.back_rank), "ticket_selection_meta": dict(meta)}


def main():
    p = argparse.ArgumentParser(description="8191组窗口全量精确消融")
    p.add_argument("--source-file", default=None)
    p.add_argument("--period-start", default="2021-01-01")
    p.add_argument("--period-end", default="2025-12-31")
    p.add_argument("--workers", type=int, default=10)
    p.add_argument("--chunk-size", type=int, default=32)
    p.add_argument("--back-weight", type=float, default=3.0)
    a = p.parse_args()
    cfg = AppConfig(ROOT_DIR)
    paths = PathManager(cfg)
    paths.ensure_dirs()
    setup_logging(paths.logs_dir, level=str(cfg.get("app.log_level", "INFO")))
    source = resolve_source_file(ROOT_DIR, source_file=a.source_file, pattern=str(cfg.get("backtest.source_pattern", "data/raw/dlt_clean_*.json")))
    source_hash = file_sha256(source)
    rows = load_clean_rows(source)
    draws = attach_rule_versions(normalize_back_draw_rows(rows, source, source_hash), list(cfg.get("backtest.rule_versions", [])))
    draw_dates = [d(x.draw_date) for x in draws]
    ps, pe = d(str(a.period_start)), d(str(a.period_end))
    pair_cfg, front_cfg, single_cfg = dict(cfg.get("backtest.pair", {})), dict(cfg.get("backtest.front", {})), dict(cfg.get("backtest.single_space", {}))
    combos, combo_mat = combo_catalog()
    dg = cache_digest(source_hash, str(draws[-1].issue_id), ps.isoformat(), pe.isoformat(), pair_cfg, front_cfg)
    cache_path = paths.processed_dir / "window_combo_exact" / f"issue_window_cache_{dg}.npz"
    partial_path = paths.processed_dir / "window_combo_exact" / f"combo_partial_{dg}.jsonl"
    t0 = time.perf_counter()
    cache_payload = build_cache(draws, draw_dates, pair_cfg, front_cfg, ps, pe, cache_path)
    cache_runtime = round(time.perf_counter() - t0, 3)
    completed: dict[str, dict] = {}
    if partial_path.exists():
        with partial_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                text = line.strip()
                if not text:
                    continue
                item = json.loads(text)
                completed[str(item["combo_id"])] = item
    remaining_idx = [i for i, combo in enumerate(combos) if str(combo["combo_id"]) not in completed]
    tasks = [{"combos": combos[i : i + max(1, int(a.chunk_size))], "combo_matrix": combo_mat[i : i + max(1, int(a.chunk_size))].tolist()} for i in range(0, len(combos), max(1, int(a.chunk_size))) if any(j in remaining_idx for j in range(i, min(i + max(1, int(a.chunk_size)), len(combos))))]
    exact = []
    t1 = time.perf_counter()
    if tasks:
        partial_path.parent.mkdir(parents=True, exist_ok=True)
        with ProcessPoolExecutor(max_workers=max(1, int(a.workers)), initializer=init_worker, initargs=(str(cache_path), float(a.back_weight))) as ex, partial_path.open("a", encoding="utf-8") as partial_handle:
            fut = {ex.submit(eval_chunk, task): task for task in tasks}
            done = 0
            for f in as_completed(fut):
                chunk_rows = f.result()
                exact.extend(chunk_rows)
                for row in chunk_rows:
                    partial_handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                    completed[str(row["combo_id"])] = row
                partial_handle.flush()
                done += 1
                print(f"[window_combo_exact] chunk {done}/{len(tasks)} done, combos={len(completed)}/{len(combos)}", flush=True)
    exact_runtime = round(time.perf_counter() - t1, 3)
    if completed:
        exact = list(completed.values())
    ranked = sorted(exact, key=combo_key, reverse=True)
    best = ranked[0]
    best_idx = next(i for i, c in enumerate(combos) if str(c["combo_id"]) == str(best["combo_id"]))
    init_worker(str(cache_path), float(a.back_weight))
    best_summary, best_rows = eval_combo(combos[best_idx], combo_mat[best_idx], True)
    pred = build_prediction(draws, draw_dates, combos[best_idx], combo_mat[best_idx], pair_cfg, front_cfg, single_cfg, float(a.back_weight))
    payload = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "source_file": str(source),
        "source_hash": source_hash,
        "source_issue_count": len(draws),
        "source_latest_issue": str(draws[-1].issue_id),
        "source_latest_draw_date": str(draws[-1].draw_date),
        "period_start": ps.isoformat(),
        "period_end": pe.isoformat(),
        "issue_count": int(len(cache_payload["issue_ids"])),
        "window_defs": [dict(x) for x in WINDOWS],
        "combo_count": len(combos),
        "ranking_rule": {"high_grade_threshold": "4+1", "priority_order": list(HIGH), "tie_breakers": ["total_profit", "winning_ticket_count", "issues_with_any_prize", "total_priority_score", "total_back_full_hit_count", "total_front_hit_count"]},
        "execution_mode": {"combo_search": "exact_all_combos", "workers": max(1, int(a.workers)), "chunk_size": max(1, int(a.chunk_size))},
        "cache_runtime_seconds": cache_runtime,
        "exact_runtime_seconds": exact_runtime,
        "exact_top10": ranked[:10],
        "exact_all": ranked,
        "best": best_summary,
        "prediction": pred,
    }
    rr = paths.reports_dir / "window_combo_exhaustive"
    rr.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = rr / f"window_combo_exhaustive_exact_{stamp}"
    run_dir.mkdir(parents=True, exist_ok=True)
    run_json = run_dir / "window_combo_exhaustive_exact.json"
    run_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    (rr / "window_combo_exhaustive_latest.json").write_text(run_json.read_text(encoding="utf-8"), encoding="utf-8")
    rows_path = run_dir / "window_combo_exhaustive_best_rows.jsonl"
    with rows_path.open("w", encoding="utf-8") as h:
        for row in best_rows:
            h.write(json.dumps(row, ensure_ascii=False) + "\n")
    (rr / "window_combo_exhaustive_best_rows_latest.jsonl").write_text(rows_path.read_text(encoding="utf-8"), encoding="utf-8")
    pred_dir = paths.reports_dir / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)
    pred_path = pred_dir / f"predict_{pred['predicted_issue_id']}_window_combo_best.json"
    pred_path.write_text(json.dumps(pred, ensure_ascii=False, indent=2), encoding="utf-8")
    (pred_dir / "predict_window_combo_best_latest.json").write_text(pred_path.read_text(encoding="utf-8"), encoding="utf-8")
    if partial_path.exists():
        partial_path.unlink()
    print(json.dumps(best_summary, ensure_ascii=False, indent=2))
    print(json.dumps({"prediction_path": str(pred_path)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
