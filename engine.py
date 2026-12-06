"""
engine.py — Silent Concierge v4.2 Pure-NumPy Hybrid Matching Engine
===================================================================
Mathematical Upgrades:
  1. Per-Domain Mean-Centered FashionCLIP 512-D embeddings (Garments & Handbags centered separately)
  2. Cross-Domain Geometry Fix: drops Scale/Proportion (index 3) and Origin tax on Garment <-> Bag pairs
  3. Domain-Aware Fusion (55% same-domain visual, 15% cross-domain visual)
  4. Context-Clean 6D Gower (zero d_world double-counting; adaptive Thermal Weight per scope)
  5. Same-Domain Contrastive Triplet-Margin Dislike Repulsion:
       P_neg(c) = gamma * max(0, min(tau, d_eff+(c)) - d_softmin-(c))
     Guarantees 0.0000 collateral damage to cross-domain items AND to any item closer to Likes than Dislikes.
  6. Strict Separation: Pure Taste Ranking vs. Slot-2 Outfit-Layering / Cross-Sell (PPMI + Layering)
  7. Section-Scoped API: run_section_matcher() & rank_all_sections() returning full #1 -> #N lists
"""

from __future__ import annotations

import math
import time
from typing import Dict, List, Optional, Tuple

import numpy as np

from catalog_data import (
    DATA_DIR,
    DEPARTMENTS,
    SEASONAL_WORLDS,
    TRAIT_NAMES,
    get_base_catalog,
    get_ppmi_lift,
)

# Global / Cross-Season 6D weights: [Material, Logo, Detail, Scale, Shine, Thermal Weight]
BASE_STYLE_WEIGHTS_6D = np.array([0.17, 0.13, 0.16, 0.16, 0.16, 0.22], dtype=np.float64)
# Fixed-Season 6D weights (when client already chose a Seasonal World): transfers aesthetic DNA cleanly
FIXED_SEASON_WEIGHTS_6D = np.array([0.21, 0.15, 0.19, 0.19, 0.18, 0.08], dtype=np.float64)
BASE_STYLE_WEIGHTS_5D = np.array([0.22, 0.16, 0.20, 0.20, 0.22], dtype=np.float64)

# Explicit luxury outfit-layering compatibility (e.g., shirt/knit inside a coat or blazer)
LAYERING_COMPAT: Dict[Tuple[str, str], float] = {
    ("Outerwear", "Tailoring & Tops"): 0.96,
    ("Tailoring & Tops", "Outerwear"): 0.96,
    ("Outerwear", "Dresses & Gowns"): 0.90,
    ("Dresses & Gowns", "Outerwear"): 0.90,
    ("Outerwear", "Trousers & Skirts"): 0.84,
    ("Trousers & Skirts", "Outerwear"): 0.84,
    ("Tailoring & Tops", "Trousers & Skirts"): 0.94,
    ("Trousers & Skirts", "Tailoring & Tops"): 0.94,
    ("Outerwear", "Handbags"): 0.90,
    ("Handbags", "Outerwear"): 0.90,
    ("Dresses & Gowns", "Handbags"): 0.95,
    ("Handbags", "Dresses & Gowns"): 0.95,
    ("Tailoring & Tops", "Handbags"): 0.86,
    ("Handbags", "Tailoring & Tops"): 0.86,
    ("Trousers & Skirts", "Handbags"): 0.84,
    ("Handbags", "Trousers & Skirts"): 0.84,
}

EMBEDDINGS_PATH = DATA_DIR / "fashionclip_embeddings.npz"
# Cache stores: (file_mtime_ns, raw_map, whitened_map)
_EMB_CACHE: Tuple[int, Dict[str, np.ndarray], Dict[str, np.ndarray]] = (-1, {}, {})


def _get_style_weights(n_dims: int, fixed_season_scope: bool = False) -> np.ndarray:
    if n_dims == 6:
        return FIXED_SEASON_WEIGHTS_6D if fixed_season_scope else BASE_STYLE_WEIGHTS_6D
    if n_dims == 5:
        return BASE_STYLE_WEIGHTS_5D
    return np.full(n_dims, 1.0 / max(n_dims, 1), dtype=np.float64)


def _get_cross_domain_weights(base_w: np.ndarray) -> np.ndarray:
    """Drops Scale/Proportion (index 3) on Garment <-> Handbag pairs and renormalizes remaining traits."""
    cross_w = base_w.copy()
    if len(cross_w) >= 4:
        cross_w[3] = 0.0
        total = float(np.sum(cross_w))
        if total > 1e-8:
            cross_w = cross_w / total
    return cross_w


def _refresh_embedding_cache() -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    global _EMB_CACHE
    if not EMBEDDINGS_PATH.is_file():
        return {}, {}
    mtime = EMBEDDINGS_PATH.stat().st_mtime_ns
    if _EMB_CACHE[0] == mtime:
        return _EMB_CACHE[1], _EMB_CACHE[2]

    bag_skus = {c["sku_id"] for c in get_base_catalog() if c["category"] == "Handbags"}
    data = np.load(EMBEDDINGS_PATH, allow_pickle=False)
    skus = [str(s) for s in data["skus"].tolist()]
    raw_mat = data["embeddings"].astype(np.float64)
    whitened_mat = raw_mat.copy()

    # Center Garments and Handbags separately to remove studio-photo offset without negative-hemisphere bias
    is_bag_mask = np.array([s in bag_skus for s in skus], dtype=bool)
    for mask in (~is_bag_mask, is_bag_mask):
        if int(np.sum(mask)) >= 2:
            sub = raw_mat[mask]
            centered = sub - np.mean(sub, axis=0, keepdims=True)
            norms = np.linalg.norm(centered, axis=1, keepdims=True)
            whitened_mat[mask] = centered / np.maximum(norms, 1e-8)

    raw_map = {sku: raw_mat[i] for i, sku in enumerate(skus)}
    whitened_map = {sku: whitened_mat[i] for i, sku in enumerate(skus)}
    _EMB_CACHE = (mtime, raw_map, whitened_map)
    return raw_map, whitened_map


def load_visual_embeddings(whitened: bool = True) -> Dict[str, np.ndarray]:
    """Loads cached 512-D FashionCLIP vectors (per-domain mean-centered by default)."""
    raw_map, whitened_map = _refresh_embedding_cache()
    return whitened_map if whitened else raw_map


def filter_active_personal_history(purchases: List[Dict]) -> List[Dict]:
    return [
        p for p in purchases
        if not p.get("is_gift", False) and not p.get("is_returned", False)
    ]


def _compute_pairwise_matrix(
    source_items: List[Dict],
    target_items: List[Dict],
    emb_map: Dict[str, np.ndarray],
    raw_emb_map: Dict[str, np.ndarray],
    visual_weight: float,
    cross_domain_visual_weight: float,
    origin_weight: float,
    fixed_season_scope: bool,
) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray], Optional[np.ndarray], bool]:
    """
    Computes exact domain-aware pairwise distance matrices between source_items (S) and target_items (T).
    Returns: (d_pairwise, d_gower, d_vis_whitened, d_vis_raw, using_fashionclip)
    """
    src_vecs = np.array([s["vector"] for s in source_items], dtype=np.float64)
    tgt_vecs = np.array([t["vector"] for t in target_items], dtype=np.float64)
    src_origins = np.array([s["origin"] for s in source_items])
    tgt_origins = np.array([t["origin"] for t in target_items])
    src_is_bag = np.array([s["category"] == "Handbags" for s in source_items], dtype=bool)
    tgt_is_bag = np.array([t["category"] == "Handbags" for t in target_items], dtype=bool)

    n_dims = src_vecs.shape[1]
    base_w = _get_style_weights(n_dims, fixed_season_scope=fixed_season_scope)
    style_w_same = base_w * (1.0 - origin_weight)
    cross_w = _get_cross_domain_weights(base_w)

    same_domain = src_is_bag[:, None] == tgt_is_bag[None, :]
    l1_per_dim = np.abs(src_vecs[:, None, :] - tgt_vecs[None, :, :]) * 0.25
    d_ord_same = np.tensordot(l1_per_dim, style_w_same, axes=([2], [0]))
    d_ord_cross = np.tensordot(l1_per_dim, cross_w, axes=([2], [0]))
    d_orig_raw = (src_origins[:, None] != tgt_origins[None, :]).astype(np.float64)
    d_gower = np.clip(
        np.where(same_domain, d_ord_same + origin_weight * d_orig_raw, d_ord_cross),
        0.0,
        1.0,
    )

    using_clip = False
    d_vis_w: Optional[np.ndarray] = None
    d_vis_r: Optional[np.ndarray] = None

    if emb_map and visual_weight > 0.0:
        s_embs = [emb for s in source_items if (emb := emb_map.get(s["sku_id"])) is not None]
        t_embs = [emb for t in target_items if (emb := emb_map.get(t["sku_id"])) is not None]
        if len(s_embs) == len(source_items) and len(t_embs) == len(target_items):
            s_mat = np.vstack(s_embs)
            t_mat = np.vstack(t_embs)
            cos_w = np.clip(s_mat @ t_mat.T, -1.0, 1.0)
            d_vis_w = (1.0 - cos_w) * 0.5
            vis_w_mat = np.where(same_domain, visual_weight, cross_domain_visual_weight)
            d_pairwise = vis_w_mat * d_vis_w + (1.0 - vis_w_mat) * d_gower
            using_clip = True

            s_raw = [emb for s in source_items if (emb := raw_emb_map.get(s["sku_id"])) is not None]
            t_raw = [emb for t in target_items if (emb := raw_emb_map.get(t["sku_id"])) is not None]
            if len(s_raw) == len(source_items) and len(t_raw) == len(target_items):
                cos_r = np.clip(np.vstack(s_raw) @ np.vstack(t_raw).T, -1.0, 1.0)
                d_vis_r = (1.0 - cos_r) * 0.5
        else:
            d_pairwise = d_gower
    else:
        d_pairwise = d_gower

    return d_pairwise, d_gower, d_vis_w, d_vis_r, using_clip


def run_baseline_mode_euclidean(
    purchases: List[Dict],
    candidate_pool: List[Dict],
    full_catalog: Optional[List[Dict]] = None,
    top_k: int = 3,
) -> Dict:
    t0 = time.perf_counter_ns()
    personal = filter_active_personal_history(purchases)
    if not personal or not candidate_pool:
        return {"no_personal_signal": True}

    hist_desc = np.array([p["vector"] for p in reversed(personal)], dtype=np.float64)
    n_dims = hist_desc.shape[1]
    weights = _get_style_weights(n_dims, fixed_season_scope=False)

    mode_vec = np.empty(n_dims, dtype=np.float64)
    for d in range(n_dims):
        col = hist_desc[:, d]
        vals, counts = np.unique(col, return_counts=True)
        tied = set(vals[counts == counts.max()].tolist())
        for v in col:
            if v in tied:
                mode_vec[d] = v
                break

    cand_vecs = np.array([c["vector"] for c in candidate_pool], dtype=np.float64)
    norm_diff = (cand_vecs - mode_vec[None, :]) / 4.0
    dists = np.sqrt(np.sum(weights[None, :] * (norm_diff ** 2), axis=1))

    owned_set = {p["sku_id"] for p in personal}
    skus = np.array([c["sku_id"] for c in candidate_pool])
    owned_flag = np.array([1 if c["sku_id"] in owned_set else 0 for c in candidate_pool])
    order = np.lexsort((skus, np.round(dists, 6), owned_flag))

    ranked: List[Dict] = []
    for idx in order:
        i_idx = int(idx)
        item = dict(candidate_pool[i_idx])
        d_val = float(dists[i_idx])
        item["distance"] = round(d_val, 4)
        item["match_pct"] = round(max(0.0, (1.0 - d_val) * 100.0), 1)
        item["already_owned"] = item["sku_id"] in owned_set
        ranked.append(item)

    unfiltered_full_dups = 0
    if full_catalog:
        full_vecs = np.array([c["vector"] for c in full_catalog], dtype=np.float64)
        full_d = np.sqrt(
            np.sum(weights[None, :] * (((full_vecs - mode_vec[None, :]) / 4.0) ** 2), axis=1)
        )
        full_skus = np.array([c["sku_id"] for c in full_catalog])
        raw_order = np.lexsort((full_skus, np.round(full_d, 6)))
        unfiltered_full_dups = sum(
            1 for idx in raw_order[:top_k] if full_catalog[int(idx)]["sku_id"] in owned_set
        )

    is_strict_quiet = bool(len(hist_desc) >= 3 and np.max(hist_desc[:, 1]) <= 1.0)
    faux_pas_count = (
        sum(1 for r in ranked[:top_k] if r["vector"][1] >= 4) if is_strict_quiet else 0
    )

    latency_ms = (time.perf_counter_ns() - t0) / 1e6
    return {
        "no_personal_signal": False,
        "mode_vector": [int(x) for x in mode_vec],
        "ranked_all": ranked,
        "top_k": ranked[:top_k],
        "latency_ms": round(latency_ms, 3),
        "unfiltered_full_dup_count": unfiltered_full_dups,
        "faux_pas_count": faux_pas_count,
        "is_quiet_client": is_strict_quiet,
    }


def _pairwise_hybrid_two_items(
    a: Dict,
    b: Dict,
    emb_map: Dict[str, np.ndarray],
    visual_weight: float,
    cross_domain_visual_weight: float = 0.15,
    origin_weight: float = 0.10,
    fixed_season_scope: bool = False,
) -> float:
    va_vec = np.array(a["vector"], dtype=np.float64)
    vb_vec = np.array(b["vector"], dtype=np.float64)
    same_domain = (a["category"] == "Handbags") == (b["category"] == "Handbags")
    base_w = _get_style_weights(len(va_vec), fixed_season_scope=fixed_season_scope)
    l1 = np.abs(va_vec - vb_vec) * 0.25
    if same_domain:
        d_gower = float(np.dot(l1, base_w * (1.0 - origin_weight))) + (
            0.0 if a["origin"] == b["origin"] else origin_weight
        )
        eff_vis_w = visual_weight
    else:
        d_gower = float(np.dot(l1, _get_cross_domain_weights(base_w)))
        eff_vis_w = cross_domain_visual_weight

    va = emb_map.get(a["sku_id"])
    vb = emb_map.get(b["sku_id"])
    if va is not None and vb is not None and eff_vis_w > 0.0:
        d_vis = (1.0 - float(np.clip(np.dot(va, vb), -1.0, 1.0))) * 0.5
        return eff_vis_w * d_vis + (1.0 - eff_vis_w) * d_gower
    return d_gower


def _build_salon_edit_3(
    ranked: List[Dict],
    personal_desc: List[Dict],
    emb_map: Dict[str, np.ndarray],
    visual_weight: float,
    cross_domain_visual_weight: float,
    fixed_season_scope: bool,
) -> List[Dict]:
    available = [
        r for r in ranked
        if not r["already_owned"] and not r["is_disliked"] and r["available_qty"] > 0
    ]
    if len(available) < 3:
        available = [r for r in ranked if not r["already_owned"] and not r["is_disliked"]]
    if not available:
        return []

    dept_counts: Dict[str, int] = {}
    for p in personal_desc:
        dept_counts[p["category"]] = dept_counts.get(p["category"], 0) + 1
    dom_dept = max(dept_counts, key=lambda d: dept_counts[d])

    chosen: List[Dict] = []
    chosen_skus: set[str] = set()

    # Slot 1: Core Taste Discovery (purest aesthetic match, zero PPMI distortion)
    slot1_cands = [r for r in available if r["category"] == dom_dept]
    slot1 = next((r for r in slot1_cands if r["subcat_owned_count"] == 0), None)
    if slot1 is None:
        slot1 = slot1_cands[0] if slot1_cands else available[0]
    s1 = dict(slot1)
    s1["salon_slot_label"] = "SLOT 1 • CORE DISCOVERY"
    s1["salon_slot_reason"] = f"Purest taste fit in {s1['category']} ({s1['world']})."
    chosen.append(s1)
    chosen_skus.add(s1["sku_id"])

    # Slot 2: Outfit Layering & Complete-the-Look (e.g., shirt under coat, bag for gown)
    cross_cands = [
        r for r in available if r["sku_id"] not in chosen_skus and r["category"] != s1["category"]
    ]
    if cross_cands:
        def layering_score(r: Dict) -> float:
            best_layer = max(
                LAYERING_COMPAT.get((p["category"], r["category"]), 0.30)
                for p in personal_desc
            )
            return (
                (1.0 - r["final_score_dist"])
                + 0.14 * r["ppmi_lift"]
                + 0.10 * best_layer
                + (0.04 if r["world"] == s1["world"] else 0.0)
            )

        slot2 = max(cross_cands, key=layering_score)
        s2 = dict(slot2)
        s2["salon_slot_label"] = "SLOT 2 • LAYERING & COMPLETE-THE-LOOK"
        s2["salon_slot_reason"] = (
            f"Outfit complement ({s2['category']}, PPMI {s2['ppmi_lift']:.2f}) "
            f"designed to layer/pair with your {s2['anchor_item']['name']}."
        )
        chosen.append(s2)
        chosen_skus.add(s2["sku_id"])
    elif len(available) > len(chosen_skus):
        slot2 = next(r for r in available if r["sku_id"] not in chosen_skus)
        s2 = dict(slot2)
        s2["salon_slot_label"] = "SLOT 2 • LAYERING & COMPLETE-THE-LOOK"
        s2["salon_slot_reason"] = f"Next strongest complement anchored to {s2['anchor_item']['name']}."
        chosen.append(s2)
        chosen_skus.add(s2["sku_id"])

    # Slot 3: Multi-Persona Stretch MMR (breaks monochrome / single-anchor filter bubbles)
    rem_cands = [r for r in available if r["sku_id"] not in chosen_skus]
    if rem_cands:
        used_anchors = {prev["anchor_item"]["sku_id"] for prev in chosen}
        used_worlds = {prev["world"] for prev in chosen}
        client_worlds = {p["world"] for p in personal_desc}

        def mmr_val(cand: Dict) -> float:
            rel = 1.0 - cand["final_score_dist"]
            max_sim = max(
                1.0 - _pairwise_hybrid_two_items(
                    cand,
                    prev,
                    emb_map,
                    visual_weight,
                    cross_domain_visual_weight,
                    fixed_season_scope=fixed_season_scope,
                )
                for prev in chosen
            )
            new_anchor_bonus = 0.14 if cand["anchor_item"]["sku_id"] not in used_anchors else 0.0
            secondary_world_bonus = (
                0.08 if (cand["world"] in client_worlds and cand["world"] not in used_worlds) else 0.0
            )
            return 0.55 * rel - 0.45 * max_sim + new_anchor_bonus + secondary_world_bonus

        slot3 = max(rem_cands, key=mmr_val)
        s3 = dict(slot3)
        s3["salon_slot_label"] = "SLOT 3 • MULTI-PERSONA STRETCH"
        s3["salon_slot_reason"] = (
            f"Surfaces your secondary aesthetic (anchored to {s3['anchor_item']['name']}) "
            f"to prevent monochrome repetition."
        )
        chosen.append(s3)

    return chosen


def run_challenger_engine(
    purchases: List[Dict],
    candidate_pool: List[Dict],
    disliked_items: Optional[List[Dict]] = None,
    reservations: Optional[Dict[str, int]] = None,
    target_worlds: Optional[List[str]] = None,
    top_k: int = 3,
    origin_weight: float = 0.10,
    visual_weight: float = 0.55,
    cross_domain_visual_weight: float = 0.15,
    beta: float = 8.0,
    enable_recency_decay: bool = False,
    half_life_steps: float = 4.0,
    fixed_season_scope: bool = False,
    use_ppmi_in_taste: bool = False,
    ppmi_weight: float = 0.06,
    subcat_saturation_penalty: float = 0.05,
    world_bonus: float = 0.05,
    repulsion_gamma: float = 0.85,
    repulsion_tau: float = 0.30,
    repulsion_beta: float = 12.0,
    use_whitened_embeddings: bool = True,
) -> Dict:
    # Preload cached RAM embeddings OUTSIDE live inference timer
    raw_emb_map, whitened_emb_map = _refresh_embedding_cache()
    active_emb_map = whitened_emb_map if use_whitened_embeddings else raw_emb_map

    t0 = time.perf_counter_ns()

    personal = filter_active_personal_history(purchases)
    if not personal or not candidate_pool:
        return {"no_personal_signal": True}

    res_map = reservations or {}
    world_set = set(target_worlds or [])
    personal_desc = list(reversed(personal))
    dislikes = list(disliked_items or [])
    disliked_skus = {d["sku_id"] for d in dislikes}
    hist_ages = np.arange(len(personal_desc), dtype=np.float64)
    n_dims = len(personal_desc[0]["vector"])

    base_w = _get_style_weights(n_dims, fixed_season_scope=fixed_season_scope)
    style_w_same = base_w * (1.0 - origin_weight)
    cross_w = _get_cross_domain_weights(base_w)

    # 1. Positive Attraction Pairwise Matrix (Per-Domain Whitened FashionCLIP + Context-Clean 6D Gower)
    d_pairwise, _, d_vis_matrix, d_vis_raw, using_fashionclip = _compute_pairwise_matrix(
        personal_desc,
        candidate_pool,
        active_emb_map,
        raw_emb_map,
        visual_weight=visual_weight,
        cross_domain_visual_weight=cross_domain_visual_weight,
        origin_weight=origin_weight,
        fixed_season_scope=fixed_season_scope,
    )

    # 2. Overflow-safe LogSumExp soft-minimum positive attraction
    if enable_recency_decay:
        decay_lambda = math.log(2.0) / max(half_life_steps, 1e-6)
        log_w = -decay_lambda * hist_ages
    else:
        log_w = np.zeros(len(personal_desc), dtype=np.float64)
    log_w -= np.max(log_w)
    log_alpha = log_w - np.log(np.sum(np.exp(log_w)))
    alpha = np.exp(log_alpha)

    z = log_alpha[:, None] - beta * d_pairwise
    z_max = np.max(z, axis=0)
    lse = z_max + np.log(np.sum(np.exp(z - z_max[None, :]), axis=0))
    eff_dist = -lse / beta
    anchor_indices = np.argmax(z, axis=0)

    # 3. Same-Domain Contrastive Triplet-Margin Dislike Repulsion
    #    - Strictly same-domain: a disliked Handbag never repels Garments (and vice versa)
    #    - Contrastive bound: P_neg(c) = gamma * max(0, min(tau, eff_dist(c)) - d_softmin-(c))
    #      => 0.0000 collateral damage if c is closer to Likes than to Dislikes
    repulsion_penalties = np.zeros(len(candidate_pool), dtype=np.float64)
    nearest_dislike_idx = np.full(len(candidate_pool), -1, dtype=np.int32)
    if dislikes and repulsion_gamma > 0.0:
        d_neg_raw, _, _, _, _ = _compute_pairwise_matrix(
            dislikes,
            candidate_pool,
            active_emb_map,
            raw_emb_map,
            visual_weight=visual_weight,
            cross_domain_visual_weight=cross_domain_visual_weight,
            origin_weight=origin_weight,
            fixed_season_scope=fixed_season_scope,
        )
        dis_is_bag = np.array([d["category"] == "Handbags" for d in dislikes], dtype=bool)
        cand_is_bag = np.array([c["category"] == "Handbags" for c in candidate_pool], dtype=bool)
        same_dom_neg = dis_is_bag[:, None] == cand_is_bag[None, :]
        has_same_dom_dis = np.any(same_dom_neg, axis=0)

        # Mask cross-domain pairs to max distance 1.0 so they never trigger repulsion
        d_neg_masked = np.where(same_dom_neg, d_neg_raw, 1.0)
        neg_logits = np.where(same_dom_neg, -repulsion_beta * d_neg_masked, -1e9)
        neg_logits -= np.max(neg_logits, axis=0, keepdims=True)
        neg_weights = np.where(same_dom_neg, np.exp(neg_logits), 0.0)
        w_sum = np.sum(neg_weights, axis=0, keepdims=True)
        neg_weights = np.divide(neg_weights, np.maximum(w_sum, 1e-12))
        d_softmin_neg = np.where(has_same_dom_dis, np.sum(neg_weights * d_neg_masked, axis=0), 1.0)

        contrastive_bound = np.minimum(repulsion_tau, eff_dist)
        repulsion_penalties = np.where(
            has_same_dom_dis,
            repulsion_gamma * np.maximum(0.0, contrastive_bound - d_softmin_neg),
            0.0,
        )
        nearest_dislike_idx = np.where(has_same_dom_dis, np.argmin(d_neg_masked, axis=0), -1)

    # 4. Guardrails + Saturation + Optional Scenario Bonus + RFID Gate
    owned_skus = {p["sku_id"] for p in personal}
    hist_vecs = np.array([p["vector"] for p in personal_desc], dtype=np.float64)
    is_strict_quiet = bool(len(hist_vecs) >= 3 and np.max(hist_vecs[:, 1]) <= 1.0)
    subcat_counts: Dict[str, int] = {}
    for p in personal:
        subcat_counts[p["sub_category"]] = subcat_counts.get(p["sub_category"], 0) + 1

    final_dist = np.empty(len(candidate_pool), dtype=np.float64)
    adj_vals = np.zeros(len(candidate_pool), dtype=np.float64)
    ppmi_vals = np.zeros(len(candidate_pool), dtype=np.float64)
    occ_flags = np.zeros(len(candidate_pool), dtype=bool)
    faux_pas_flags = np.zeros(len(candidate_pool), dtype=bool)
    rfid_risk_flags = np.zeros(len(candidate_pool), dtype=bool)
    avail_qtys = np.zeros(len(candidate_pool), dtype=np.int32)
    owned_flag = np.zeros(len(candidate_pool), dtype=np.int32)
    disliked_flag = np.zeros(len(candidate_pool), dtype=np.int32)

    for m, c in enumerate(candidate_pool):
        is_owned = c["sku_id"] in owned_skus
        is_disliked = c["sku_id"] in disliked_skus
        sat_cnt = subcat_counts.get(c["sub_category"], 0)
        avail_qty = max(0, int(c["stock_qty"]) - int(res_map.get(c["sku_id"], 0)))
        avail_qtys[m] = avail_qty

        best_ppmi = max(get_ppmi_lift(p["sub_category"], c["sub_category"]) for p in personal_desc)
        ppmi_vals[m] = best_ppmi
        c_world = c.get("world", c.get("climate", ""))
        occ_hit = bool(world_set and c_world in world_set and not fixed_season_scope)
        occ_flags[m] = occ_hit

        adj = float(repulsion_penalties[m])
        if is_disliked:
            disliked_flag[m] = 1
        if is_owned:
            owned_flag[m] = 1
        elif not is_disliked:
            if sat_cnt > 0:
                adj += subcat_saturation_penalty * min(sat_cnt, 3)
            if use_ppmi_in_taste:
                adj -= ppmi_weight * best_ppmi
            if occ_hit:
                adj -= world_bonus
            if is_strict_quiet and c["vector"][1] >= 4:
                adj += 0.25
                faux_pas_flags[m] = True
            if avail_qty == 1 and int(c.get("rfid_last_seen_mins", 5)) > 15:
                adj += 0.03
                rfid_risk_flags[m] = True
            elif avail_qty == 0:
                adj += 0.35

        adj_vals[m] = adj
        final_dist[m] = max(0.0, min(1.0, float(eff_dist[m]) + adj))

    skus = np.array([c["sku_id"] for c in candidate_pool])
    order = np.lexsort((skus, np.round(final_dist, 6), owned_flag, disliked_flag))

    ranked: List[Dict] = []
    for idx in order:
        i_idx = int(idx)
        c = dict(candidate_pool[i_idx])
        anc_i = int(anchor_indices[i_idx])
        anc_item = personal_desc[anc_i]
        is_cross_dom = (anc_item["category"] == "Handbags") != (c["category"] == "Handbags")
        active_w = cross_w if is_cross_dom else style_w_same
        dim_diffs = np.abs(np.array(anc_item["vector"]) - np.array(c["vector"]))
        dim_contrib = (dim_diffs * 0.25) * active_w
        nd_i = int(nearest_dislike_idx[i_idx])

        c["eff_gower_dist"] = round(float(eff_dist[i_idx]), 4)
        c["repulsion_penalty"] = round(float(repulsion_penalties[i_idx]), 4)
        c["ranking_adj"] = round(float(adj_vals[i_idx]), 4)
        c["final_score_dist"] = round(float(final_dist[i_idx]), 4)
        c["rank_score_pct"] = round(max(0.0, min(99.5, (1.0 - float(final_dist[i_idx])) * 100.0)), 1)
        c["aesthetic_fit_pct"] = round(max(0.0, min(99.5, (1.0 - float(eff_dist[i_idx])) * 100.0)), 1)
        c["visual_sim_pct"] = (
            round(max(0.0, (1.0 - float(d_vis_matrix[anc_i, i_idx])) * 100.0), 1)
            if d_vis_matrix is not None
            else None
        )
        c["raw_visual_sim_pct"] = (
            round(max(0.0, (1.0 - float(d_vis_raw[anc_i, i_idx])) * 100.0), 1)
            if d_vis_raw is not None
            else None
        )
        c["visual_weight_used"] = round(
            (cross_domain_visual_weight if is_cross_dom else visual_weight) * 100.0
        )
        c["cross_domain_anchor"] = is_cross_dom
        c["using_fashionclip"] = using_fashionclip
        c["whitened_embeddings"] = bool(use_whitened_embeddings and using_fashionclip)
        c["occasion_matched"] = bool(occ_flags[i_idx])
        c["ppmi_lift"] = round(float(ppmi_vals[i_idx]), 2)
        c["already_owned"] = c["sku_id"] in owned_skus
        c["is_disliked"] = c["sku_id"] in disliked_skus
        c["nearest_dislike_name"] = dislikes[nd_i]["name"] if nd_i >= 0 else None
        c["subcat_owned_count"] = subcat_counts.get(c["sub_category"], 0)
        c["faux_pas_blocked"] = bool(faux_pas_flags[i_idx])
        c["rfid_risk"] = bool(rfid_risk_flags[i_idx])
        c["available_qty"] = int(avail_qtys[i_idx])
        c["anchor_item"] = anc_item
        c["anchor_weight_pct"] = round(float(alpha[anc_i]) * 100.0, 1)
        c["anchor_gower_dist"] = round(float(d_pairwise[anc_i, i_idx]), 4)
        c["origin_matched_anchor"] = anc_item["origin"] == c["origin"]
        c["per_dim_diffs"] = {
            TRAIT_NAMES[k]: {
                "anchor_val": int(anc_item["vector"][k]),
                "cand_val": int(c["vector"][k]),
                "abs_diff": int(dim_diffs[k]),
                "gower_penalty": round(float(dim_contrib[k]), 4),
            }
            for k in range(n_dims)
        }
        ranked.append(c)

    top_k_pure = ranked[:top_k]
    salon_edit_3 = _build_salon_edit_3(
        ranked,
        personal_desc,
        active_emb_map,
        visual_weight if using_fashionclip else 0.0,
        cross_domain_visual_weight if using_fashionclip else 0.0,
        fixed_season_scope=fixed_season_scope,
    )
    faux_pas_top3 = (
        sum(1 for r in top_k_pure if r["vector"][1] >= 4) if is_strict_quiet else 0
    )

    latency_ms = (time.perf_counter_ns() - t0) / 1e6
    return {
        "no_personal_signal": False,
        "ranked_all": ranked,
        "top_k": top_k_pure,
        "salon_edit_3": salon_edit_3,
        "latency_ms": round(latency_ms, 3),
        "history_weights": [round(float(a) * 100.0, 1) for a in alpha],
        "recency_enabled": enable_recency_decay,
        "using_fashionclip": using_fashionclip,
        "whitened_embeddings": bool(use_whitened_embeddings and using_fashionclip),
        "fixed_season_scope": fixed_season_scope,
        "is_quiet_client": is_strict_quiet,
        "faux_pas_count": faux_pas_top3,
        "faux_pas_blocked_total": int(np.sum(faux_pas_flags)),
        "personal_desc": personal_desc,
    }


def run_section_matcher(
    purchases: List[Dict],
    catalog: List[Dict],
    section_field: str,
    section_value: str,
    disliked_items: Optional[List[Dict]] = None,
    reservations: Optional[Dict[str, int]] = None,
    top_k: int = 10,
    enable_recency_decay: bool = False,
) -> Dict:
    """
    Ranks 100% of pieces inside one specific section (Seasonal World or Clothing Category)
    using the client's full cross-world Style DNA (solving section cold-start cleanly).
    """
    section_pool = [c for c in catalog if c.get(section_field) == section_value]
    if not section_pool:
        return {"no_personal_signal": True, "section_value": section_value, "pool_size": 0}

    res = run_challenger_engine(
        purchases=purchases,
        candidate_pool=section_pool,
        disliked_items=disliked_items,
        reservations=reservations,
        top_k=min(top_k, len(section_pool)),
        fixed_season_scope=(section_field == "world"),
        use_ppmi_in_taste=False,
        enable_recency_decay=enable_recency_decay,
    )
    res["section_field"] = section_field
    res["section_value"] = section_value
    res["pool_size"] = len(section_pool)
    return res


def rank_all_sections(
    purchases: List[Dict],
    catalog: List[Dict],
    section_field: str = "world",
    disliked_items: Optional[List[Dict]] = None,
    reservations: Optional[Dict[str, int]] = None,
    top_k: int = 10,
    enable_recency_decay: bool = False,
) -> Dict[str, Dict]:
    """Runs independent full-list ranking across every Seasonal World or Clothing Category."""
    keys = SEASONAL_WORLDS if section_field == "world" else DEPARTMENTS
    return {
        sec: run_section_matcher(
            purchases=purchases,
            catalog=catalog,
            section_field=section_field,
            section_value=sec,
            disliked_items=disliked_items,
            reservations=reservations,
            top_k=top_k,
            enable_recency_decay=enable_recency_decay,
        )
        for sec in keys
    }


# Warm both raw and per-domain whitened RAM caches at module startup
_refresh_embedding_cache()