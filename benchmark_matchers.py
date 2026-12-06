"""
benchmark_matchers.py — Standalone Offline Temporal Benchmark for Silent Concierge
==================================================================================
Pits:
  1. Baseline   : Recency-tie-broken per-dimension .mode() + Weighted Euclidean (L2)
  2. Ablation   : Item-to-Item Recency-Decayed LogSumExp + Weighted Gower (No Dedup)
  3. Challenger : Item-to-Item Recency-Decayed LogSumExp + Weighted Gower + Wardrobe Dedup

Usage:
  # 1. Stress-test on realistic 5,000-row multi-occasion & taste-drift luxury benchmark:
  python benchmark_matchers.py --realistic-5k

  # 2. Run on your own CSVs (auto-detects appy.py OR War Room schema.sql headers):
  python benchmark_matchers.py --catalog data/master_product_catalog.csv --history data/vip_global_history.csv
"""

from __future__ import annotations

import argparse
import math
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


# ==============================================================================
# 1. MATCHER IMPLEMENTATIONS (PURE NUMPY, DETERMINISTIC, ZERO LLMs)
# ==============================================================================
class BaselineModeEuclideanMatcher:
    """
    Faithful vectorized implementation of War Room Spec matcher.py:
      - Independent per-dimension .mode() with most-recent tie-breaking (Open Decision 1)
      - Equal-weight Euclidean distance over 1..5 style traits (Open Decision 3)
      - Deterministic tie-break: (round(dist, 6) ASC, sku_id ASC)
    """

    name = "Baseline (Recency .mode() + Weighted L2)"

    def __init__(self, n_dims: int, weights: Optional[np.ndarray] = None):
        self.weights = (
            np.asarray(weights, dtype=np.float64)
            if weights is not None
            else np.full(n_dims, 1.0 / n_dims, dtype=np.float64)
        )

    @staticmethod
    def _compute_mode_vector(hist_vecs_desc: np.ndarray) -> np.ndarray:
        n_dims = hist_vecs_desc.shape[1]
        mode_vec = np.empty(n_dims, dtype=np.float64)
        for d in range(n_dims):
            col = hist_vecs_desc[:, d]
            vals, counts = np.unique(col, return_counts=True)
            max_freq = counts.max()
            tied = set(vals[counts == max_freq].tolist())
            # Earliest appearance in DESC order = most recent transaction
            for v in col:
                if v in tied:
                    mode_vec[d] = v
                    break
        return mode_vec

    def recommend(
        self,
        hist_vecs_desc: np.ndarray,
        hist_origins_desc: np.ndarray,
        hist_ages_desc: np.ndarray,
        owned_mask: np.ndarray,
        cand_vecs: np.ndarray,
        cand_origins: np.ndarray,
        cand_skus: np.ndarray,
        top_k: int = 3,
    ) -> np.ndarray:
        mode_vec = self._compute_mode_vector(hist_vecs_desc)
        diffs = cand_vecs - mode_vec[None, :]
        dists = np.sqrt(np.sum(self.weights[None, :] * (diffs * diffs), axis=1))
        order = np.lexsort((cand_skus, np.round(dists, 6)))
        return cand_skus[order[:top_k]]


class ChallengerItemGowerLogSumExpMatcher:
    """
    Single Highest-Impact Algorithmic Upgrade:
      - Preserves all client personas via Item-to-Item comparison (no .mode() Chimera collapse)
      - Pairwise Weighted Gower distance: normalized L1 on 1..5 traits + soft origin affinity
      - Exponential recency decay aggregated via numerically stable LogSumExp
      - Explicit wardrobe-deduplication penalty applied BEFORE Top-K cutoff
    """

    def __init__(
        self,
        n_dims: int,
        origin_weight: float = 0.15,
        half_life: float = 180.0,
        beta: float = 8.0,
        dedup_penalty: float = 0.25,
        label: Optional[str] = None,
    ):
        self.origin_weight = float(origin_weight)
        self.style_weights = np.full(
            n_dims, (1.0 - self.origin_weight) / n_dims, dtype=np.float64
        )
        self.decay_lambda = math.log(2.0) / max(half_life, 1e-6)
        self.beta = float(beta)
        self.dedup_penalty = float(dedup_penalty)
        self.name = label or (
            f"Challenger (Item-Gower LSE + Dedup={self.dedup_penalty:.2f})"
        )

    def recommend(
        self,
        hist_vecs_desc: np.ndarray,
        hist_origins_desc: np.ndarray,
        hist_ages_desc: np.ndarray,
        owned_mask: np.ndarray,
        cand_vecs: np.ndarray,
        cand_origins: np.ndarray,
        cand_skus: np.ndarray,
        top_k: int = 3,
    ) -> np.ndarray:
        # 1. Pairwise Gower distance matrix: shape (N_hist, M_cand), strictly in [0, 1]
        l1_ord = np.abs(hist_vecs_desc[:, None, :] - cand_vecs[None, :, :]) * 0.25
        d_ord = np.tensordot(l1_ord, self.style_weights, axes=([2], [0]))
        d_orig = (hist_origins_desc[:, None] != cand_origins[None, :]).astype(np.float64)
        d_gower = d_ord + self.origin_weight * d_orig

        # 2. Normalized exponential recency weights in log-space
        log_w = -self.decay_lambda * hist_ages_desc
        log_w -= np.max(log_w)
        log_alpha = log_w - np.log(np.sum(np.exp(log_w)))

        # 3. Overflow-safe LogSumExp soft-minimum distance across past purchases
        z = log_alpha[:, None] - self.beta * d_gower
        z_max = np.max(z, axis=0)
        lse = z_max + np.log(np.sum(np.exp(z - z_max[None, :]), axis=0))
        eff_dist = -lse / self.beta

        # 4. Wardrobe deduplication penalty BEFORE Top-K selection
        if self.dedup_penalty > 0.0:
            eff_dist = eff_dist + self.dedup_penalty * owned_mask.astype(np.float64)

        order = np.lexsort((cand_skus, np.round(eff_dist, 6)))
        return cand_skus[order[:top_k]]


# ==============================================================================
# 2. REALISTIC 5,000-ROW LUXURY BENCHMARK GENERATOR (NON-TAUTOLOGICAL)
# ==============================================================================
def generate_realistic_5k_dataset(
    n_transactions: int = 5000,
    n_clients: int = 200,
    n_skus: int = 120,
    seed: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Independent econometric Random Utility / Multinomial Logit luxury dataset:
      - 120 SKUs across 4 categories (30/cat) & 5 origins, mirroring catalog collinearity
      - 200 VIPs over 36 months: 40% Single-Persona, 40% Bimodal Multi-Occasion, 20% Drift
      - 15% gift transactions (filtered identically for all models)
      - ~88% novel style discovery / ~12% replenishment
    """
    rng = np.random.default_rng(seed)
    categories = ["Ready-to-Wear", "Handbags", "Shoes", "Jewelry"]
    origins = [
        "Paris Atelier",
        "Florence Leathercraft",
        "Milanese Tailoring",
        "Scottish Highlands",
        "Place Vendôme Jeweler",
    ]

    catalog_rows = []
    for idx in range(n_skus):
        cat = categories[idx % len(categories)]
        orig = origins[idx % len(origins)]
        glamour = rng.normal(0.0, 1.0)
        quiet_mat = rng.choice([3, 4, 5], p=[0.10, 0.30, 0.60])
        logo = int(np.clip(np.round(2.4 + 1.3 * rng.normal()), 1, 5))
        detail = int(np.clip(np.round(3.0 + 1.3 * glamour + 0.5 * rng.normal()), 1, 5))
        silhouette = int(np.clip(np.round(3.0 - 1.2 * glamour + 0.7 * rng.normal()), 1, 5))
        shiny = int(np.clip(np.round(3.0 + 1.35 * glamour + 0.5 * rng.normal()), 1, 5))

        catalog_rows.append(
            {
                "sku_id": f"SKU_{idx + 1:03d}",
                "item_category": cat,
                "craftsmanship_origin": orig,
                "style_v1": int(quiet_mat),
                "style_v2": logo,
                "style_v3": detail,
                "style_v4": silhouette,
                "style_v5": shiny,
            }
        )
    catalog_df = pd.DataFrame(catalog_rows)
    style_cols = ["style_v1", "style_v2", "style_v3", "style_v4", "style_v5"]

    archetypes = np.array(
        [
            [5, 1, 1, 5, 1],  # Quiet Luxury Minimalist Outerwear
            [5, 1, 5, 1, 5],  # High-Glamour Evening Gala
            [4, 4, 3, 2, 4],  # Statement Monogram / Street Luxury
            [4, 2, 3, 5, 3],  # Resort / Fluid Tailoring
        ],
        dtype=np.float64,
    )
    true_util_w = np.array([0.20, 0.35, 0.15, 0.08, 0.22], dtype=np.float64)

    client_meta = {}
    for c_idx in range(n_clients):
        cid = f"TOKEN_{c_idx + 1:04d}"
        if c_idx < int(0.40 * n_clients):
            cohort = "single_persona"
            p_primary = archetypes[c_idx % len(archetypes)]
            p_secondary = p_primary
        elif c_idx < int(0.80 * n_clients):
            cohort = "bimodal_multi_occasion"
            p_primary = archetypes[0] if c_idx % 2 == 0 else archetypes[3]
            p_secondary = archetypes[1] if c_idx % 2 == 0 else archetypes[2]
        else:
            cohort = "taste_drift"
            p_primary = archetypes[2]
            p_secondary = archetypes[0]

        client_meta[cid] = {
            "cohort": cohort,
            "p1": p_primary,
            "p2": p_secondary,
            "pref_origin": origins[c_idx % len(origins)],
            "owned": set(),
        }

    cat_cache = {}
    for cat, grp in catalog_df.groupby("item_category"):
        cat_cache[cat] = (
            grp["sku_id"].to_numpy(),
            grp[style_cols].to_numpy(dtype=np.float64),
            grp["craftsmanship_origin"].to_numpy(),
        )

    start_ts = pd.Timestamp("2024-01-01T09:00:00Z")
    offsets_sec = np.sort(rng.integers(0, 36 * 30 * 86400, size=n_transactions))
    client_ids = list(client_meta.keys())
    assigned_clients = rng.choice(client_ids, size=n_transactions, replace=True)

    tx_rows = []
    for i in range(n_transactions):
        cid = assigned_clients[i]
        meta = client_meta[cid]
        ts = start_ts + pd.Timedelta(seconds=int(offsets_sec[i]))
        progress = i / n_transactions
        is_gift = int(rng.random() < 0.15)
        cat = categories[int(rng.integers(0, len(categories)))]
        skus, vecs, origs = cat_cache[cat]

        if is_gift:
            chosen_idx = int(rng.integers(0, len(skus)))
        else:
            if meta["cohort"] == "single_persona":
                target_vec = meta["p1"]
            elif meta["cohort"] == "bimodal_multi_occasion":
                target_vec = meta["p1"] if rng.random() < 0.55 else meta["p2"]
            else:
                target_vec = meta["p1"] if progress < 0.70 else meta["p2"]

            l1_dist = np.sum(
                true_util_w[None, :] * (np.abs(vecs - target_vec[None, :]) / 4.0), axis=1
            )
            orig_bonus = 0.25 * (origs == meta["pref_origin"]).astype(np.float64)
            repeat_pen = np.array(
                [2.2 if s in meta["owned"] else 0.0 for s in skus], dtype=np.float64
            )
            logits = -10.5 * l1_dist + orig_bonus - repeat_pen
            logits -= np.max(logits)
            probs = np.exp(logits)
            probs /= probs.sum()
            chosen_idx = int(rng.choice(len(skus), p=probs))
            meta["owned"].add(skus[chosen_idx])

        tx_rows.append(
            {
                "tx_id": f"TX_{i + 1:06d}",
                "client_token": cid,
                "sku_id": skus[chosen_idx],
                "purchased_at": ts.isoformat(),
                "is_gift": is_gift,
                "cohort": meta["cohort"],
            }
        )

    return catalog_df, pd.DataFrame(tx_rows)


# ==============================================================================
# 3. SCHEMA NORMALIZATION (SUPPORTS BOTH appy.py AND WAR ROOM SPEC CSVs)
# ==============================================================================
def load_and_normalize(
    catalog_path: Optional[str],
    history_path: Optional[str],
    use_realistic_5k: bool,
    seed: int,
) -> Tuple[pd.DataFrame, pd.DataFrame, List[str], bool]:
    if use_realistic_5k:
        cat_df, hist_df = generate_realistic_5k_dataset(seed=seed)
    else:
        if not catalog_path or not history_path:
            raise ValueError("Provide --catalog and --history, or pass --realistic-5k.")
        cat_df = pd.read_csv(catalog_path)
        hist_df = pd.read_csv(history_path)

    sku_col_cat = "sku_id" if "sku_id" in cat_df.columns else "style_code"
    sku_col_hist = "sku_id" if "sku_id" in hist_df.columns else "style_code"
    client_col = "client_token" if "client_token" in hist_df.columns else "client_id"

    cat_df = cat_df.rename(columns={sku_col_cat: "sku_id"}).copy()
    hist_df = hist_df.rename(
        columns={sku_col_hist: "sku_id", client_col: "client_id"}
    ).copy()

    if all(f"style_v{i}" in cat_df.columns for i in range(1, 6)):
        style_cols = [f"style_v{i}" for i in range(1, 6)]
    else:
        candidate_cols = [
            "material_tier",
            "logo_prominence",
            "detail_complexity",
            "silhouette_length",
            "color_palette",
            "shiny_index",
        ]
        style_cols = [c for c in candidate_cols if c in cat_df.columns]
    if not style_cols:
        raise ValueError(f"Could not locate style columns in catalog: {list(cat_df.columns)}")

    if "item_category" not in cat_df.columns:
        cat_df["item_category"] = "ALL"
    if "craftsmanship_origin" not in cat_df.columns:
        cat_df["craftsmanship_origin"] = "UNKNOWN"

    drop_overlap = [c for c in style_cols + ["item_category", "craftsmanship_origin"] if c in hist_df.columns]
    merged = hist_df.drop(columns=drop_overlap).merge(
        cat_df[["sku_id", "item_category", "craftsmanship_origin"] + style_cols],
        on="sku_id",
        how="inner",
    )

    if "is_gift" in merged.columns:
        merged = merged.loc[merged["is_gift"] == 0].copy()
    elif "gift_receipt_flag" in merged.columns:
        personal_mask = merged["gift_receipt_flag"] == 0
        if {"purchased_size", "core_rtw_size", "core_shoe_size"}.issubset(merged.columns):
            size_ok = (
                ((merged["item_category"] == "Ready-to-Wear") & (merged["purchased_size"] == merged["core_rtw_size"]))
                | ((merged["item_category"] == "Shoes") & (merged["purchased_size"] == merged["core_shoe_size"]))
                | (~merged["item_category"].isin(["Ready-to-Wear", "Shoes"]))
            )
            personal_mask = personal_mask & size_ok
        merged = merged.loc[personal_mask].copy()

    has_timestamps = "purchased_at" in merged.columns
    if has_timestamps:
        ts = pd.to_datetime(merged["purchased_at"], utc=True, errors="coerce")
        if ts.isna().any():
            has_timestamps = False
        else:
            merged["ts_days"] = (ts - ts.min()).dt.total_seconds() / 86400.0
    if not has_timestamps:
        merged["ts_days"] = np.arange(len(merged), dtype=np.float64)

    merged["row_seq"] = np.arange(len(merged))
    if "cohort" not in merged.columns:
        merged["cohort"] = "all"

    return cat_df, merged, style_cols, has_timestamps


# ==============================================================================
# 4. TEMPORAL EVALUATION ENGINE + BOOTSTRAP SIGNIFICANCE + NOISE ROBUSTNESS
# ==============================================================================
@dataclass
class EvalCase:
    client_id: str
    cohort: str
    category: str
    target_sku: str
    target_is_repeat: bool
    is_quiet_luxury: bool
    hist_vecs_desc: np.ndarray
    hist_origins_desc: np.ndarray
    hist_ages_desc: np.ndarray
    owned_mask: np.ndarray


def build_temporal_eval_cases(
    cat_df: pd.DataFrame,
    hist_df: pd.DataFrame,
    style_cols: List[str],
    has_timestamps: bool,
    top_k: int = 3,
) -> Tuple[List[EvalCase], Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]], int]:
    origin_vocab = {o: idx for idx, o in enumerate(sorted(cat_df["craftsmanship_origin"].unique()))}
    cat_df = cat_df.copy()
    cat_df["origin_id"] = cat_df["craftsmanship_origin"].map(origin_vocab).astype(np.int64)
    hist_df = hist_df.copy()
    hist_df["origin_id"] = hist_df["craftsmanship_origin"].map(origin_vocab).astype(np.int64)

    cand_pools: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for cat, grp in cat_df.groupby("item_category"):
        grp_sorted = grp.sort_values("sku_id")
        cand_pools[str(cat)] = (
            grp_sorted[style_cols].to_numpy(dtype=np.float64),
            grp_sorted["origin_id"].to_numpy(dtype=np.int64),
            grp_sorted["sku_id"].to_numpy(),
        )

    logo_idx = (
        style_cols.index("logo_prominence")
        if "logo_prominence" in style_cols
        else (style_cols.index("style_v2") if "style_v2" in style_cols else None)
    )

    eval_cases: List[EvalCase] = []
    skipped_trivial = 0

    for cid, grp in hist_df.groupby("client_id"):
        grp = grp.sort_values(["ts_days", "row_seq"], ascending=[True, True])
        if len(grp) < 2:
            continue

        test_row = grp.iloc[-1]
        target_cat = test_row["item_category"]
        if len(cand_pools[target_cat][2]) <= top_k:
            skipped_trivial += 1
            continue

        train_all = grp.loc[grp["ts_days"] < test_row["ts_days"]] if has_timestamps else grp.iloc[:-1]
        train_cat = train_all.loc[train_all["item_category"] == target_cat]
        train_df = train_cat if not train_cat.empty else train_all
        if train_df.empty:
            continue

        train_desc = train_df.iloc[::-1]
        hist_vecs_desc = train_desc[style_cols].to_numpy(dtype=np.float64)
        hist_origins_desc = train_desc["origin_id"].to_numpy(dtype=np.int64)

        if has_timestamps:
            hist_ages_desc = np.maximum(
                float(test_row["ts_days"]) - train_desc["ts_days"].to_numpy(dtype=np.float64),
                0.0,
            )
        else:
            hist_ages_desc = np.arange(len(train_desc), dtype=np.float64)

        owned_skus = set(train_df["sku_id"].tolist())
        pool_skus = cand_pools[target_cat][2]
        owned_mask = np.array([s in owned_skus for s in pool_skus], dtype=bool)
        is_quiet = bool(np.mean(hist_vecs_desc[:, logo_idx]) <= 1.5) if logo_idx is not None else False

        eval_cases.append(
            EvalCase(
                client_id=str(cid),
                cohort=str(test_row["cohort"]),
                category=str(target_cat),
                target_sku=str(test_row["sku_id"]),
                target_is_repeat=bool(test_row["sku_id"] in owned_skus),
                is_quiet_luxury=is_quiet,
                hist_vecs_desc=hist_vecs_desc,
                hist_origins_desc=hist_origins_desc,
                hist_ages_desc=hist_ages_desc,
                owned_mask=owned_mask,
            )
        )

    return eval_cases, cand_pools, skipped_trivial


def evaluate_matcher(
    matcher,
    eval_cases: List[EvalCase],
    cand_pools: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]],
    logo_idx: Optional[int],
    top_k: int = 3,
    timing_repeats: int = 5,
    noise_seed: int = 123,
) -> Dict[str, Any]:
    n = len(eval_cases)
    hits = np.zeros(n, dtype=np.float64)
    ndcgs = np.zeros(n, dtype=np.float64)
    dup_rates = np.zeros(n, dtype=np.float64)
    faux_pas_flags: List[float] = []
    clean_recs: List[np.ndarray] = []

    # Warm-up pass
    for case in eval_cases[: min(10, n)]:
        c_vecs, c_origs, c_skus = cand_pools[case.category]
        matcher.recommend(
            case.hist_vecs_desc, case.hist_origins_desc, case.hist_ages_desc,
            case.owned_mask, c_vecs, c_origs, c_skus, top_k=top_k,
        )

    # Accuracy pass
    for idx, case in enumerate(eval_cases):
        c_vecs, c_origs, c_skus = cand_pools[case.category]
        recs = matcher.recommend(
            case.hist_vecs_desc, case.hist_origins_desc, case.hist_ages_desc,
            case.owned_mask, c_vecs, c_origs, c_skus, top_k=top_k,
        )
        clean_recs.append(recs)

        if case.target_sku in recs:
            rank = int(np.where(recs == case.target_sku)[0][0]) + 1
            hits[idx] = 1.0
            ndcgs[idx] = 1.0 / math.log2(rank + 1)

        sku_to_owned = dict(zip(c_skus.tolist(), case.owned_mask.tolist()))
        dup_rates[idx] = sum(sku_to_owned[s] for s in recs) / len(recs)

        if case.is_quiet_luxury and logo_idx is not None:
            sku_to_logo = dict(zip(c_skus.tolist(), c_vecs[:, logo_idx].tolist()))
            faux_pas_flags.append(1.0 if any(sku_to_logo[s] >= 4.0 for s in recs) else 0.0)

    # Latency benchmark pass
    latencies_ms = np.empty(n * timing_repeats, dtype=np.float64)
    pos = 0
    for _ in range(timing_repeats):
        for case in eval_cases:
            c_vecs, c_origs, c_skus = cand_pools[case.category]
            t0 = time.perf_counter_ns()
            matcher.recommend(
                case.hist_vecs_desc, case.hist_origins_desc, case.hist_ages_desc,
                case.owned_mask, c_vecs, c_origs, c_skus, top_k=top_k,
            )
            latencies_ms[pos] = (time.perf_counter_ns() - t0) / 1e6
            pos += 1

    # Tagging-noise robustness pass (15% +/-1 catalog perturbations)
    rng = np.random.default_rng(noise_seed)
    noisy_pools = {}
    for cat, (c_vecs, c_origs, c_skus) in cand_pools.items():
        noise_mask = rng.random(c_vecs.shape) < 0.15
        delta = rng.choice([-1.0, 1.0], size=c_vecs.shape) * noise_mask
        noisy_pools[cat] = (np.clip(c_vecs + delta, 1.0, 5.0), c_origs, c_skus)

    overlaps = np.zeros(n, dtype=np.float64)
    for idx, case in enumerate(eval_cases):
        n_vecs, n_origs, n_skus = noisy_pools[case.category]
        noisy_recs = matcher.recommend(
            case.hist_vecs_desc, case.hist_origins_desc, case.hist_ages_desc,
            case.owned_mask, n_vecs, n_origs, n_skus, top_k=top_k,
        )
        overlaps[idx] = len(set(clean_recs[idx]).intersection(set(noisy_recs))) / top_k

    return {
        "name": matcher.name,
        "hits": hits,
        "ndcgs": ndcgs,
        "dup_rates": dup_rates,
        "hit_rate_at_3": float(np.mean(hits)),
        "ndcg_at_3": float(np.mean(ndcgs)),
        "dup_rate_at_3": float(np.mean(dup_rates)),
        "faux_pas_rate": float(np.mean(faux_pas_flags)) if faux_pas_flags else float("nan"),
        "noise_retention": float(np.mean(overlaps)),
        "p50_ms": float(np.percentile(latencies_ms, 50)),
        "p95_ms": float(np.percentile(latencies_ms, 95)),
        "p99_ms": float(np.percentile(latencies_ms, 99)),
    }


def paired_bootstrap_ci(
    challenger_scores: np.ndarray,
    baseline_scores: np.ndarray,
    n_boot: int = 1000,
    seed: int = 42,
) -> Tuple[float, float, float]:
    diffs = challenger_scores - baseline_scores
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diffs), size=(n_boot, len(diffs)))
    boot_means = diffs[idx].mean(axis=1)
    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    return float(diffs.mean()), float(lo), float(hi)


# ==============================================================================
# 5. CLI ENTRYPOINT & REPORT RENDERING
# ==============================================================================
def main() -> None:
    parser = argparse.ArgumentParser(description="Silent Concierge Offline Matcher Benchmark")
    parser.add_argument("--catalog", type=str, default=None, help="Path to master_product_catalog.csv")
    parser.add_argument("--history", type=str, default=None, help="Path to 5,000-row purchase history CSV")
    parser.add_argument("--realistic-5k", action="store_true", help="Run built-in realistic 5,000-row benchmark")
    parser.add_argument("--origin-weight", type=float, default=0.15)
    parser.add_argument("--beta", type=float, default=8.0)
    parser.add_argument("--dedup-penalty", type=float, default=0.25)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    use_realistic = args.realistic_5k or (args.catalog is None and args.history is None)
    cat_df, hist_df, style_cols, has_timestamps = load_and_normalize(
        args.catalog, args.history, use_realistic, args.seed
    )
    eval_cases, cand_pools, skipped_trivial = build_temporal_eval_cases(
        cat_df, hist_df, style_cols, has_timestamps, top_k=3
    )
    if not eval_cases:
        raise RuntimeError("No valid temporal evaluation cases found (need candidate pools > 3).")

    repeat_share = float(np.mean([c.target_is_repeat for c in eval_cases]))
    n_dims = len(style_cols)
    half_life = 180.0 if has_timestamps else 5.0
    logo_idx = (
        style_cols.index("logo_prominence")
        if "logo_prominence" in style_cols
        else (style_cols.index("style_v2") if "style_v2" in style_cols else None)
    )

    print("=" * 94)
    print("SILENT CONCIERGE — TEMPORAL OFFLINE BENCHMARK (NEXT-PURCHASE PREDICTION)")
    print("=" * 94)
    print(f"Dataset Mode       : {'Built-in Realistic 5,000-Row Luxury Benchmark' if use_realistic else args.history}")
    print(f"Personal Txns Used : {len(hist_df):,} | Catalog SKUs: {len(cat_df):,} | Style Dims ({n_dims}): {style_cols}")
    print(f"Temporal Ordering  : {'Real timestamps (days, half-life=180d)' if has_timestamps else 'Sequence proxy (steps, half-life=5)'}")
    print(f"Evaluated Clients  : {len(eval_cases):,} (Skipped {skipped_trivial} trivial <=3-SKU category cases)")
    print(f"Repeat Target Rate : {repeat_share * 100:.1f}% of held-out last purchases were exact repeats of prior SKUs")
    if repeat_share > 0.70:
        print(
            "⚠️  DATA TAUTOLOGY WARNING: >70% of test targets are exact repeat SKUs (closet clones).\n"
            "    Raw HitRate@3 rewards closet duplication on this CSV! Compare against --realistic-5k\n"
            "    and check the Ablation (No Dedup) row below."
        )
    print("-" * 94)

    matchers = [
        BaselineModeEuclideanMatcher(n_dims=n_dims),
        ChallengerItemGowerLogSumExpMatcher(
            n_dims=n_dims, origin_weight=args.origin_weight, half_life=half_life,
            beta=args.beta, dedup_penalty=0.0, label="Ablation   (Item-Gower LSE, No Dedup)",
        ),
        ChallengerItemGowerLogSumExpMatcher(
            n_dims=n_dims, origin_weight=args.origin_weight, half_life=half_life,
            beta=args.beta, dedup_penalty=args.dedup_penalty,
            label=f"Challenger (Item-Gower LSE + Dedup={args.dedup_penalty:.2f})",
        ),
    ]

    results = [evaluate_matcher(m, eval_cases, cand_pools, logo_idx=logo_idx, top_k=3) for m in matchers]

    header = (
        f"{'Model':<44} | {'Hit@3':>7} | {'NDCG@3':>7} | {'Dup@3':>7} | "
        f"{'FauxPas':>7} | {'NoiseR':>6} | {'p95 ms':>7}"
    )
    print(header)
    print("-" * len(header))
    for r in results:
        fp_str = f"{r['faux_pas_rate'] * 100:6.1f}%" if not math.isnan(r["faux_pas_rate"]) else "   N/A "
        print(
            f"{r['name']:<44} | {r['hit_rate_at_3'] * 100:6.2f}% | {r['ndcg_at_3']:7.4f} | "
            f"{r['dup_rate_at_3'] * 100:6.1f}% | {fp_str} | {r['noise_retention'] * 100:5.1f}% | "
            f"{r['p95_ms']:6.3f}ms"
        )

    base, ablat, chall = results[0], results[1], results[2]
    print("\n" + "=" * 94)
    print("STATISTICAL SIGNIFICANCE (1,000-RESAMPLE PAIRED CLIENT BOOTSTRAP, 95% CI)")
    print("=" * 94)
    for label, cand_res in [("Ablation (No Dedup) vs Baseline", ablat), ("Full Challenger vs Baseline", chall)]:
        d_hit, lo_h, hi_h = paired_bootstrap_ci(cand_res["hits"], base["hits"])
        d_ndcg, lo_n, hi_n = paired_bootstrap_ci(cand_res["ndcgs"], base["ndcgs"])
        sig_h = "SIGNIFICANT" if (lo_h > 0 or hi_h < 0) else "NOT SIG"
        sig_n = "SIGNIFICANT" if (lo_n > 0 or hi_n < 0) else "NOT SIG"
        print(f"{label:<33} | ΔHit@3: {d_hit*100:+6.2f}% [{lo_h*100:+6.2f}%, {hi_h*100:+6.2f}%] ({sig_h})")
        print(f"{'':<33} | ΔNDCG@3: {d_ndcg:+6.4f} [{lo_n:+6.4f}, {hi_n:+6.4f}] ({sig_n})")

    cohorts = sorted(set(c.cohort for c in eval_cases))
    if len(cohorts) > 1:
        print("\n" + "=" * 94)
        print("COHORT SLICE BREAKDOWN (NDCG@3 / DUPLICATE RATE@3)")
        print("=" * 94)
        for coh in cohorts:
            mask = np.array([c.cohort == coh for c in eval_cases], dtype=bool)
            print(
                f"Cohort: {coh:<24} (n={mask.sum():3d}) | "
                f"Baseline NDCG={base['ndcgs'][mask].mean():.4f} (Dup={base['dup_rates'][mask].mean()*100:4.1f}%) | "
                f"Challenger NDCG={chall['ndcgs'][mask].mean():.4f} (Dup={chall['dup_rates'][mask].mean()*100:4.1f}%)"
            )

    sla_ok = chall["p95_ms"] < 50.0
    print("\n" + "-" * 94)
    print(
        f"EDGE SLA CHECK (<50 ms Hard Limit): Challenger p50={chall['p50_ms']:.3f}ms | "
        f"p95={chall['p95_ms']:.3f}ms | p99={chall['p99_ms']:.3f}ms -> {'PASS' if sla_ok else 'FAIL'}"
    )
    print("=" * 94)


if __name__ == "__main__":
    main()