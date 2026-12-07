"""
stress_test_math.py — Pure-Math Adversarial Stress Test for Silent Concierge v4.2
=================================================================================
Validates mathematical invariants on the 64-SKU catalog + (64, 512) FashionCLIP matrix,
benchmarking the exact production configuration (repulsion_gamma=0.0) alongside the
optional contrastive-repulsion research config (repulsion_gamma=0.85).

Run:
  python stress_test_math.py
"""

from __future__ import annotations

import math
import random
from typing import Dict, List

import numpy as np

from catalog_data import SEASONAL_WORLDS, get_base_catalog
from engine import (
    load_visual_embeddings,
    run_baseline_mode_euclidean,
    run_challenger_engine,
    run_section_matcher,
)


def _ndcg_at_k(ranked_skus: List[str], target_sku: str, k: int = 3) -> float:
    if target_sku in ranked_skus[:k]:
        pos = ranked_skus.index(target_sku) + 1
        return 1.0 / math.log2(pos + 1)
    return 0.0


def test_1_whitening_anisotropy(catalog: List[Dict]) -> bool:
    print("\n=== TEST 1: RAW vs. PER-DOMAIN WHITENED FASHIONCLIP ANISOTROPY ===")
    raw_map = load_visual_embeddings(whitened=False)
    wht_map = load_visual_embeddings(whitened=True)
    if len(raw_map) < len(catalog):
        print(f"SKIP/FAIL: Only {len(raw_map)}/{len(catalog)} embeddings found in data/fashionclip_embeddings.npz")
        return False

    skus = [c["sku_id"] for c in catalog]
    r_mat = np.vstack([raw_map[s] for s in skus])
    w_mat = np.vstack([wht_map[s] for s in skus])

    tri = np.triu_indices(len(skus), k=1)
    r_sims = (r_mat @ r_mat.T)[tri]
    w_sims = (w_mat @ w_mat.T)[tri]

    r_spread = float(np.percentile(r_sims, 90) - np.percentile(r_sims, 10))
    w_spread = float(np.percentile(w_sims, 90) - np.percentile(w_sims, 10))

    print(
        f"Raw CLIP Cosine      | mean={np.mean(r_sims):.3f}, std={np.std(r_sims):.3f}, "
        f"P90-P10 spread={r_spread:.3f}"
    )
    print(
        f"Whitened CLIP Cosine | mean={np.mean(w_sims):.3f}, std={np.std(w_sims):.3f}, "
        f"P90-P10 spread={w_spread:.3f} ({w_spread / max(r_spread, 1e-6):.2f}x wider dynamic range)"
    )

    s_shirt, s_tux, s_gown = raw_map["MV-CTY-602"], raw_map["MV-TOP-204"], raw_map["MV-EVE-702"]
    w_shirt, w_tux, w_gown = wht_map["MV-CTY-602"], wht_map["MV-TOP-204"], wht_map["MV-EVE-702"]
    raw_margin = float(s_shirt @ s_tux) - float(s_shirt @ s_gown)
    wht_margin = float(w_shirt @ w_tux) - float(w_shirt @ w_gown)
    print(
        f"Pair Audit (Poplin -> Tuxedo vs Gown): "
        f"Raw=({float(s_shirt @ s_tux):.3f} vs {float(s_shirt @ s_gown):.3f}, gap={raw_margin:.3f}) | "
        f"Whitened=({float(w_shirt @ w_tux):.3f} vs {float(w_shirt @ w_gown):.3f}, gap={wht_margin:.3f})"
    )
    passed = (
        abs(float(np.mean(w_sims))) < 0.05
        and w_spread > r_spread
        and wht_margin > raw_margin * 2.0
    )
    print(f"RESULT: {'PASS' if passed else 'FAIL'}")
    return passed


def test_2_dislike_repulsion_and_collateral(by_sku: Dict[str, Dict], catalog: List[Dict]) -> bool:
    print("\n=== TEST 2: EXACT-SKU SUPPRESSION & CONTRASTIVE DISLIKE ZERO COLLATERAL ===")
    likes = [by_sku["MV-CTY-602"], by_sku["MV-WIN-501"], by_sku["MV-EVE-702"]]
    dislikes = [by_sku["MV-TOP-204"], by_sku["MV-OUT-302"]]
    pool = [c for c in catalog if c["sku_id"] not in {p["sku_id"] for p in likes}]

    no_rep = run_challenger_engine(likes, pool, disliked_items=[], top_k=5, repulsion_gamma=0.0)
    with_rep = run_challenger_engine(likes, pool, disliked_items=dislikes, top_k=5, repulsion_gamma=0.0)

    r_no = {c["sku_id"]: i + 1 for i, c in enumerate(no_rep["ranked_all"])}
    r_yes = {c["sku_id"]: i + 1 for i, c in enumerate(with_rep["ranked_all"])}
    pen_map = {c["sku_id"]: c["repulsion_penalty"] for c in with_rep["ranked_all"]}

    tux_before, tux_after = r_no["MV-TOP-204"], r_yes["MV-TOP-204"]
    bomber_before, bomber_after = r_no["MV-OUT-302"], r_yes["MV-OUT-302"]
    quiet_pen = pen_map["MV-WIN-505"]
    top3_disliked = sum(1 for c in with_rep["top_k"][:3] if c["is_disliked"])

    print(f"Explicit Pass MV-TOP-204 (Tuxedo Shirt)   : Rank #{tux_before} -> #{tux_after}/{len(pool)}")
    print(f"Explicit Pass MV-OUT-302 (Monogram Bomber): Rank #{bomber_before} -> #{bomber_after}/{len(pool)}")
    print(f"Collateral Penalty on Quiet Cashmere Dress: {quiet_pen:.4f} (target: 0.0000)")
    print(f"Suppressed SKUs in Top-3                  : {top3_disliked} (target: 0)")

    passed = (
        tux_after >= len(pool) - 1
        and bomber_after >= len(pool) - 1
        and quiet_pen == 0.0
        and top3_disliked == 0
    )
    print(f"RESULT: {'PASS' if passed else 'FAIL'}")
    return passed


def test_3_cross_season_cold_start(by_sku: Dict[str, Dict], catalog: List[Dict]) -> bool:
    print("\n=== TEST 3: CROSS-SEASON COLD-START SECTION TRANSFER (WINTER -> EVENING) ===")
    winter_quiet_likes = [
        by_sku["MV-OUT-101"],
        by_sku["MV-WIN-501"],
        by_sku["MV-TOP-104"],
        by_sku["MV-WIN-505"],
    ]
    res = run_section_matcher(
        purchases=winter_quiet_likes,
        catalog=catalog,
        section_field="world",
        section_value="Evening & Gala",
        top_k=10,
    )
    top3 = res["top_k"][:3]
    print("Top-3 Evening & Gala for Quiet Winter-Only Client:")
    for i, c in enumerate(top3, start=1):
        print(
            f"  #{i}: {c['name']} ({c['sku_id']}) | Logo={c['vector'][1]}, "
            f"Warm={c['vector'][5]}, Score={c['rank_score_pct']}%"
        )

    max_logo_top3 = max(c["vector"][1] for c in top3)
    quiet_hit = any(c["archetype"] == "quiet" for c in top3)
    passed = (max_logo_top3 <= 2) and quiet_hit and (res["faux_pas_count"] == 0)
    print(f"RESULT: {'PASS' if passed else 'FAIL'}")
    return passed


def test_4_layering_and_pure_taste_separation(by_sku: Dict[str, Dict], catalog: List[Dict]) -> bool:
    print("\n=== TEST 4: PURE TASTE vs. SLOT-2 OUTFIT LAYERING ===")
    coat_history = [by_sku["MV-OUT-101"], by_sku["MV-WIN-501"], by_sku["MV-CTY-601"]]
    pool = [c for c in catalog if c["sku_id"] not in {p["sku_id"] for p in coat_history}]

    res = run_challenger_engine(coat_history, pool, top_k=3, repulsion_gamma=0.0)
    s1, s2, s3 = res["salon_edit_3"][:3]
    print(f"Slot 1 (Core Taste) : {s1['name']} [{s1['category']}]")
    print(f"Slot 2 (Layering)   : {s2['name']} [{s2['category']}] — {s2['salon_slot_reason']}")
    print(f"Slot 3 (Stretch)    : {s3['name']} [{s3['category']}]")

    passed = (s2["category"] != s1["category"]) and (
        s2["category"] in {"Tailoring & Tops", "Trousers & Skirts", "Handbags", "Dresses & Gowns"}
    )
    print(f"RESULT: {'PASS' if passed else 'FAIL'}")
    return passed


def test_5_synthetic_500_client_ablation(catalog: List[Dict]) -> bool:
    print("\n=== TEST 5: 500-CLIENT MULTI-PERSONA SECTION BENCHMARK & LATENCY ===")
    rng = random.Random(42)
    by_arch: Dict[str, List[Dict]] = {}
    for c in catalog:
        by_arch.setdefault(c["archetype"], []).append(c)
    archetypes = sorted(by_arch.keys())

    prod_ndcgs, rep_ndcgs, b_ndcgs = [], [], []
    prod_intrusions, b_intrusions = [], []
    latencies: List[float] = []

    for _ in range(500):
        liked_a, liked_b, hated_a = rng.sample(archetypes, 3)
        target_world = rng.choice(SEASONAL_WORLDS)

        target_cands = [
            c for c in catalog
            if c["world"] == target_world and c["archetype"] in {liked_a, liked_b}
        ]
        if not target_cands:
            continue
        target_item = rng.choice(target_cands)

        hist_pool = [
            c for c in catalog
            if c["archetype"] in {liked_a, liked_b} and c["sku_id"] != target_item["sku_id"]
        ]
        purchases = rng.sample(hist_pool, k=min(4, len(hist_pool)))
        purchase_skus = {p["sku_id"] for p in purchases}

        hated_pool = [
            c for c in catalog
            if c["archetype"] == hated_a and c["world"] != target_world
        ]
        dislikes = rng.sample(hated_pool, k=min(2, len(hated_pool)))

        section_pool = [
            c for c in catalog
            if c["world"] == target_world and c["sku_id"] not in purchase_skus
        ]

        prod_out = run_challenger_engine(
            purchases,
            section_pool,
            disliked_items=dislikes,
            fixed_season_scope=True,
            top_k=3,
            repulsion_gamma=0.0,  # Exact production config in appy.py
        )
        rep_out = run_challenger_engine(
            purchases,
            section_pool,
            disliked_items=dislikes,
            fixed_season_scope=True,
            top_k=3,
            repulsion_gamma=0.85,
        )
        b_out = run_baseline_mode_euclidean(purchases, section_pool, top_k=3)

        prod_ndcgs.append(_ndcg_at_k([x["sku_id"] for x in prod_out["ranked_all"]], target_item["sku_id"], k=3))
        rep_ndcgs.append(_ndcg_at_k([x["sku_id"] for x in rep_out["ranked_all"]], target_item["sku_id"], k=3))
        b_ndcgs.append(_ndcg_at_k([x["sku_id"] for x in b_out["ranked_all"]], target_item["sku_id"], k=3))

        prod_intrusions.append(sum(1 for x in prod_out["top_k"][:3] if x["archetype"] == hated_a) / 3.0)
        b_intrusions.append(sum(1 for x in b_out["top_k"][:3] if x["archetype"] == hated_a) / 3.0)
        latencies.append(float(prod_out["latency_ms"]))

    prod_mean = float(np.mean(prod_ndcgs))
    rep_mean = float(np.mean(rep_ndcgs))
    b_mean = float(np.mean(b_ndcgs))
    lift_pct = (prod_mean / max(b_mean, 1e-9) - 1.0) * 100.0
    prod_intr_pct = float(np.mean(prod_intrusions)) * 100.0
    b_intr_pct = float(np.mean(b_intrusions)) * 100.0
    p50 = float(np.percentile(latencies, 50))
    p95 = float(np.percentile(latencies, 95))
    p99 = float(np.percentile(latencies, 99))

    print(
        f"Within-Section NDCG@3     | Baseline={b_mean:.4f} vs Prod (gamma=0.0)={prod_mean:.4f} "
        f"({lift_pct:+.1f}%) | Research (gamma=0.85)={rep_mean:.4f}"
    )
    print(f"Disliked-Style Intrusion  | Baseline={b_intr_pct:.1f}% vs Prod={prod_intr_pct:.1f}%")
    print(f"Edge Latency (<50 ms SLA) | p50={p50:.3f} ms | p95={p95:.3f} ms | p99={p99:.3f} ms")

    passed = (prod_mean > b_mean) and (prod_intr_pct < b_intr_pct) and (p99 < 5.0)
    print(f"RESULT: {'PASS' if passed else 'FAIL'}")
    return passed


def main() -> None:
    catalog = get_base_catalog()
    by_sku = {c["sku_id"]: c for c in catalog}

    results = [
        test_1_whitening_anisotropy(catalog),
        test_2_dislike_repulsion_and_collateral(by_sku, catalog),
        test_3_cross_season_cold_start(by_sku, catalog),
        test_4_layering_and_pure_taste_separation(by_sku, catalog),
        test_5_synthetic_500_client_ablation(catalog),
    ]
    print("\n" + "=" * 68)
    print(f"OVERALL v4.2 MATH STRESS TEST: {sum(results)}/{len(results)} GATES PASSED")
    print("=" * 68)
    if not all(results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()