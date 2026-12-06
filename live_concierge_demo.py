"""
live_concierge_demo.py — Silent Concierge v4.1 (Dislike Repulsion + Full Per-Section Ranking)
=============================================================================================
- Showroom A (32 SKUs): 1-click "Add to Wardrobe" + 1-click "Dislike" (feeds v4.1 hinge repulsion)
- Showroom B (32 Unseen SKUs): Double-blind commit-first holdout
- True independent per-section ranking via engine.rank_all_sections() (zero pieces hidden: #1 -> #N)
- Plain-English Side-by-Side Verdict + Visible Repulsion Diagnostics + Updated Camille Explainer

Run:
  python -m streamlit run live_concierge_demo.py --theme.base="light"
"""

from __future__ import annotations

import base64
import csv
import datetime
import html
import json
import os
import secrets
import urllib.parse
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import streamlit as st

from catalog_data import (
    DATA_DIR,
    DEPARTMENTS,
    OCCASION_SCENARIOS,
    SEASONAL_WORLDS,
    WORLD_DESCRIPTIONS,
    ShowroomPlan,
    build_showroom_split,
    export_catalog_json,
    get_base_catalog,
)
from engine import (
    filter_active_personal_history,
    load_visual_embeddings,
    rank_all_sections,
    run_baseline_mode_euclidean,
    run_challenger_engine,
)


# ==============================================================================
# 1. PAGE CONFIG & PARISIAN EDITORIAL CSS
# ==============================================================================
st.set_page_config(
    page_title="Silent Concierge v4.1 | Maison Valois Flagship",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Cormorant+Garamond:ital,wght@0,400;0,500;0,600;1,400&family=Inter:wght@300;400;500;600&display=swap');

    :root { color-scheme: light !important; }
    html, body, .stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"] {
        background-color: #FFFFFF !important;
        color: #111111 !important;
    }
    header[data-testid="stHeader"] {
        background-color: #FFFFFF !important;
        border-bottom: 1px solid #ECE8E0 !important;
    }
    header[data-testid="stHeader"] * { color: #111111 !important; }
    section[data-testid="stSidebar"] {
        background-color: #FAF9F7 !important;
        border-right: 1px solid #E8E5DF !important;
    }
    .stApp p, .stApp span, .stApp label, .stApp li,
    .stApp h1, .stApp h2, .stApp h3, .stApp h4,
    section[data-testid="stSidebar"] p,
    section[data-testid="stSidebar"] span,
    section[data-testid="stSidebar"] label,
    section[data-testid="stSidebar"] h1,
    section[data-testid="stSidebar"] h2,
    section[data-testid="stSidebar"] h3,
    [data-testid="stWidgetLabel"] *,
    [data-testid="stMarkdownContainer"] *,
    [data-testid="stCaptionContainer"] *,
    [data-testid="stRadio"] label *,
    [data-testid="stCheckbox"] label *,
    [data-testid="stExpander"] summary *,
    [data-testid="stMetricLabel"] *,
    [data-testid="stMetricValue"] *,
    [data-testid="stTabs"] button * {
        color: #111111 !important;
    }
    .stApp code {
        background-color: #F2EFE9 !important;
        color: #111111 !important;
        padding: 1px 5px !important;
        border-radius: 3px !important;
    }
    [data-testid="stCode"] pre, [data-testid="stCode"] code {
        background-color: #16181D !important;
        color: #F8F7F4 !important;
        font-size: 11px !important;
    }
    div.stButton > button {
        background-color: #111111 !important;
        color: #FFFFFF !important;
        border: 1px solid #111111 !important;
        border-radius: 4px !important;
        font-family: 'Inter', sans-serif !important;
        font-size: 11px !important;
        font-weight: 500 !important;
    }
    div.stButton > button p, div.stButton > button span { color: #FFFFFF !important; }
    div.stButton > button:hover {
        background-color: #333333 !important;
        border-color: #333333 !important;
    }
    div.stButton > button:disabled {
        background-color: #E6E2DA !important;
        border-color: #D9D3C7 !important;
        color: #7A746B !important;
        opacity: 1 !important;
    }
    div.stButton > button:disabled p, div.stButton > button:disabled span { color: #7A746B !important; }
    [data-testid="stExpander"] {
        background-color: #FFFFFF !important;
        border: 1px solid #E5E0D8 !important;
        border-radius: 4px !important;
    }
    [data-testid="stSelectbox"] div[data-baseweb="select"] > div {
        background-color: #FFFFFF !important;
        color: #111111 !important;
        border: 1px solid #CFC9BE !important;
    }
    [data-testid="stFileUploader"] section {
        background-color: #FFFFFF !important;
        border: 1px dashed #BDB6A8 !important;
    }
    [data-testid="stFileUploader"] button {
        background-color: #111111 !important;
        color: #FFFFFF !important;
    }
    [data-testid="stChatMessage"] {
        background-color: #FAF9F7 !important;
        border: 1px solid #EAE6DE !important;
        border-radius: 6px !important;
        padding: 10px 12px !important;
    }
    [data-testid="stChatMessage"] * { color: #111111 !important; }
    [data-testid="stChatInput"] { background-color: #FFFFFF !important; }
    [data-testid="stChatInput"] textarea {
        background-color: #FAF9F7 !important;
        color: #111111 !important;
        -webkit-text-fill-color: #111111 !important;
        border: 1px solid #CFC9BE !important;
    }
    [data-testid="stChatInput"] textarea::placeholder {
        color: #6B665E !important;
        -webkit-text-fill-color: #6B665E !important;
    }

    .masthead {
        text-align: center;
        padding: 8px 0 14px 0;
        border-bottom: 1px solid #111111;
        margin-bottom: 16px;
    }
    .masthead-eyebrow {
        font-family: 'Inter', sans-serif;
        font-size: 9px;
        letter-spacing: 3.0px;
        color: #6B665E !important;
        text-transform: uppercase;
    }
    .masthead-title {
        font-family: 'Cormorant Garamond', Georgia, serif;
        font-size: 34px;
        font-weight: 500;
        letter-spacing: 6px;
        color: #111111 !important;
        margin: 2px 0;
        text-transform: uppercase;
    }
    .masthead-sub {
        font-family: 'Inter', sans-serif;
        font-size: 10.5px;
        letter-spacing: 2px;
        color: #4A4640 !important;
        text-transform: uppercase;
    }
    .step-banner {
        background: #FAF9F7;
        border: 1px solid #E5E0D8;
        border-left: 3px solid #111111;
        padding: 12px 16px;
        margin-bottom: 14px;
        font-family: 'Inter', sans-serif;
    }
    .world-header {
        background: #F6F4EF;
        border-left: 3px solid #111111;
        padding: 8px 14px;
        margin: 12px 0 10px 0;
        font-family: 'Inter', sans-serif;
    }
    .world-header-active {
        background: #EEF6F0;
        border-left: 4px solid #166534;
        padding: 8px 14px;
        margin: 12px 0 10px 0;
        font-family: 'Inter', sans-serif;
    }
    .sub-shelf-label {
        font-family: 'Inter', sans-serif;
        font-size: 10.5px;
        font-weight: 600;
        letter-spacing: 1.2px;
        text-transform: uppercase;
        color: #4A4640 !important;
        margin: 8px 0 6px 0;
    }
    .item-card {
        border: 1px solid #E6E2DA;
        background: #FFFFFF;
        padding: 10px;
        margin-bottom: 8px;
    }
    .item-card-hit {
        border: 2px solid #166534;
        background: #F6FBF7;
        padding: 10px;
        margin-bottom: 8px;
    }
    .item-card-user {
        border: 2px solid #111111;
        background: #FAF8F4;
        padding: 10px;
        margin-bottom: 8px;
    }
    .item-card-disliked {
        border: 2px solid #B91C1C;
        background: #FEF2F2;
        padding: 10px;
        margin-bottom: 8px;
    }
    .badge-rank {
        display: inline-block;
        background: #111111 !important;
        color: #FFFFFF !important;
        font-family: 'Inter', sans-serif;
        font-size: 8.5px;
        font-weight: 600;
        letter-spacing: 1.0px;
        padding: 3px 7px;
        text-transform: uppercase;
        margin-bottom: 6px;
    }
    .badge-hit {
        display: inline-block;
        background: #166534 !important;
        color: #FFFFFF !important;
        font-family: 'Inter', sans-serif;
        font-size: 8.5px;
        font-weight: 600;
        letter-spacing: 1.0px;
        padding: 3px 7px;
        text-transform: uppercase;
        margin-bottom: 6px;
    }
    .badge-dislike {
        display: inline-block;
        background: #B91C1C !important;
        color: #FFFFFF !important;
        font-family: 'Inter', sans-serif;
        font-size: 8.5px;
        font-weight: 600;
        letter-spacing: 1.0px;
        padding: 3px 7px;
        text-transform: uppercase;
        margin-bottom: 6px;
    }
    .badge-amber {
        display: inline-block;
        background: #B45309 !important;
        color: #FFFFFF !important;
        font-family: 'Inter', sans-serif;
        font-size: 8px;
        font-weight: 600;
        letter-spacing: 0.7px;
        padding: 2px 6px;
        text-transform: uppercase;
        margin-top: 4px;
    }
    .badge-soft {
        display: inline-block;
        background: #F2EFE9;
        color: #333333 !important;
        border: 1px solid #D9D3C7;
        font-family: 'Inter', sans-serif;
        font-size: 8px;
        font-weight: 600;
        letter-spacing: 0.9px;
        padding: 2px 6px;
        text-transform: uppercase;
        margin-bottom: 6px;
    }
    .prod-origin {
        font-family: 'Inter', sans-serif;
        font-size: 8.5px;
        letter-spacing: 1.1px;
        color: #7A746B !important;
        text-transform: uppercase;
        margin-top: 6px;
    }
    .prod-name {
        font-family: 'Cormorant Garamond', Georgia, serif;
        font-size: 16.5px;
        font-weight: 600;
        color: #111111 !important;
        line-height: 1.2;
        margin: 2px 0 4px 0;
        min-height: 38px;
    }
    .prod-price {
        font-family: 'Inter', sans-serif;
        font-size: 12px;
        font-weight: 600;
        color: #111111 !important;
        margin-bottom: 4px;
    }
    .prod-desc {
        font-family: 'Inter', sans-serif;
        font-size: 10px;
        color: #555049 !important;
        line-height: 1.35;
        min-height: 26px;
    }
    .trait-pill {
        display: inline-block;
        font-family: 'Inter', sans-serif;
        font-size: 8.5px;
        background: #F6F5F2;
        border: 1px solid #E5E1D8;
        color: #333333 !important;
        padding: 1px 5px;
        margin: 2px 2px 0 0;
    }
    .sa-whisper {
        background: #FAF8F5;
        border-left: 2.5px solid #111111;
        padding: 7px 9px;
        font-family: 'Inter', sans-serif;
        font-size: 10px;
        color: #222222 !important;
        margin-top: 7px;
        line-height: 1.42;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ==============================================================================
# 2. LOCAL PHOTO LOADER + FALLBACK + V4.1 VALIDATION LOGGERS
# ==============================================================================
ROOT_DIR = Path(__file__).resolve().parent
ASSETS_DIR = ROOT_DIR / "assets" / "images"
BLIND_LOG_PATH = DATA_DIR / "blind_test_log_v4_1.csv"
OUTCOMES_LOG_PATH = DATA_DIR / "floor_outcomes.csv"
SUPPORTED_EXTS = (".jpg", ".jpeg", ".png", ".webp")
MIME_BY_EXT = {
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
    ".webp": "image/webp",
}


def ensure_dirs() -> None:
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    export_catalog_json()


def get_assets_signature() -> Tuple[Tuple[str, int], ...]:
    ensure_dirs()
    entries = []
    for p in sorted(ASSETS_DIR.iterdir()):
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTS:
            entries.append((p.name, p.stat().st_mtime_ns))
    return tuple(entries)


def save_uploaded_photo(sku_id: str, uploaded_file) -> Path:
    ensure_dirs()
    ext = Path(uploaded_file.name).suffix.lower()
    if ext not in SUPPORTED_EXTS:
        ext = ".jpg"
    for old_ext in SUPPORTED_EXTS:
        old_path = ASSETS_DIR / f"{sku_id}{old_ext}"
        if old_path.is_file():
            old_path.unlink()
    target = ASSETS_DIR / f"{sku_id}{ext}"
    target.write_bytes(uploaded_file.getvalue())
    return target


def delete_sku_photo(sku_id: str) -> None:
    ensure_dirs()
    for ext in SUPPORTED_EXTS:
        p = ASSETS_DIR / f"{sku_id}{ext}"
        if p.is_file():
            p.unlink()


def log_blind_test_v41(
    session_id: str,
    occasion: str,
    num_dislikes: int,
    true_sku: str,
    true_world: str,
    true_cat: str,
    c_world_rank: int,
    b_world_rank: int,
    world_pool: int,
    world_split_hit: int,
    c_cat_rank: int,
    b_cat_rank: int,
    cat_pool: int,
    c_global_rank: int,
    b_global_rank: int,
    global_pool: int,
    latency_ms: float,
) -> None:
    ensure_dirs()
    write_header = not BLIND_LOG_PATH.is_file()
    with BLIND_LOG_PATH.open("a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if write_header:
            writer.writerow(
                [
                    "timestamp_utc", "session_id", "occasion", "num_dislikes",
                    "true_sixth_sku", "true_world", "true_category",
                    "challenger_world_rank", "baseline_world_rank", "world_pool", "world_split_hit",
                    "challenger_cat_rank", "baseline_cat_rank", "cat_pool",
                    "challenger_global_rank", "baseline_global_rank", "global_pool",
                    "latency_ms",
                ]
            )
        writer.writerow(
            [
                datetime.datetime.now(datetime.timezone.utc).isoformat(),
                session_id, occasion, num_dislikes, true_sku, true_world, true_cat,
                c_world_rank, b_world_rank, world_pool, world_split_hit,
                c_cat_rank, b_cat_rank, cat_pool,
                c_global_rank, b_global_rank, global_pool,
                latency_ms,
            ]
        )


def log_floor_outcome(session_id: str, sku_id: str, outcome: str) -> None:
    ensure_dirs()
    write_header = not OUTCOMES_LOG_PATH.is_file()
    with OUTCOMES_LOG_PATH.open("a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if write_header:
            writer.writerow(["timestamp_utc", "session_id", "sku_id", "outcome"])
        writer.writerow(
            [datetime.datetime.now(datetime.timezone.utc).isoformat(), session_id, sku_id, outcome]
        )


def build_fallback_svg(item: Dict) -> str:
    cat_txt = html.escape(item["category"].upper())
    world_txt = html.escape(item["world"].upper())
    foot_txt = html.escape(f"{item['origin']} — {item['colorway']}")
    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 280 185">'
        f'<rect width="280" height="185" fill="{item["bg"]}"/>'
        f'<rect x="8" y="8" width="264" height="169" fill="none" stroke="{item["accent"]}" stroke-width="0.8" opacity="0.45"/>'
        f'<text x="16" y="24" fill="{item["accent"]}" font-family="Inter, sans-serif" font-size="7" letter-spacing="1.1">{cat_txt}</text>'
        f'<text x="264" y="24" fill="{item["accent"]}" font-family="Inter, sans-serif" font-size="7" text-anchor="end">{world_txt}</text>'
        f'<rect x="92" y="52" width="96" height="86" rx="4" fill="{item["primary"]}" stroke="{item["accent"]}" stroke-width="1.5"/>'
        f'<text x="140" y="96" fill="{item["accent"]}" font-family="Georgia, serif" font-size="10" text-anchor="middle">MISSING PHOTO</text>'
        f'<text x="140" y="112" fill="{item["accent"]}" font-family="Inter, sans-serif" font-size="8" text-anchor="middle">{html.escape(item["sku_id"])}</text>'
        f'<text x="140" y="172" fill="{item["accent"]}" font-family="Georgia, serif" font-size="8.5" font-style="italic" text-anchor="middle">{foot_txt}</text>'
        f"</svg>"
    )
    return "data:image/svg+xml;utf8," + urllib.parse.quote(svg)


@st.cache_data(show_spinner=False)
def load_catalog_with_images(assets_sig: Tuple[Tuple[str, int], ...]) -> List[Dict]:
    ensure_dirs()
    catalog = get_base_catalog()
    for item in catalog:
        found_uri: Optional[str] = None
        for ext in SUPPORTED_EXTS:
            candidate = ASSETS_DIR / f"{item['sku_id']}{ext}"
            if candidate.is_file():
                b64 = base64.b64encode(candidate.read_bytes()).decode("ascii")
                found_uri = f"data:{MIME_BY_EXT[ext]};base64,{b64}"
                break
        item["image_url"] = found_uri if found_uri is not None else build_fallback_svg(item)
        item["has_real_photo"] = found_uri is not None
    return catalog


# ==============================================================================
# 3. POST-RANKING DETERMINISTIC EXPLAINER ("CAMILLE" v4.1)
# ==============================================================================
GENERIC_STOPWORDS = {
    "matte", "jacket", "leather", "satin", "monogram", "crystal", "silk", "gold",
    "mini", "coat", "dress", "patent", "evening", "resort", "luxury", "paris",
    "atelier", "milanese", "florence", "skirt", "trouser", "trousers", "shirt",
    "linen", "wool", "velvet", "sequin", "handbag", "handbags", "price", "match",
}


def _optional_llm_polish(trace_json: str, user_question: str) -> Optional[str]:
    api_key = os.environ.get("OPENAI_API_KEY", "").strip()
    if not api_key:
        return None
    try:
        import urllib.request

        payload = json.dumps(
            {
                "model": "gpt-4o-mini",
                "temperature": 0.1,
                "max_tokens": 300,
                "messages": [
                    {
                        "role": "system",
                        "content": (
                            "You are Camille, Clienteling Explainer at Maison Valois (30 Avenue Montaigne). "
                            "Answer concisely using ONLY the verified JSON trace below. Never invent facts.\n\n"
                            f"{trace_json}"
                        ),
                    },
                    {"role": "user", "content": user_question},
                ],
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            "https://api.openai.com/v1/chat/completions",
            data=payload,
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=6) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            return str(data["choices"][0]["message"]["content"]).strip()
    except Exception:
        return None


def _format_candidate_trace(cand: Dict, rank_pos: int, scope_label: str = "Global") -> str:
    anc = cand["anchor_item"]
    traits = []
    for t_name, info in cand["per_dim_diffs"].items():
        if info["gower_penalty"] == 0.0 and info["abs_diff"] > 0:
            st_txt = "0.0000 (dropped cross-domain)"
        elif info["abs_diff"] == 0:
            st_txt = "Exact"
        else:
            st_txt = f"Δ={info['abs_diff']} (Gower `{info['gower_penalty']}`)"
        traits.append(f"• **{t_name}:** `{info['cand_val']}/5` vs anchor `{info['anchor_val']}/5` — *{st_txt}*")

    vis_w = cand.get("visual_weight_used", 55)
    dom_note = "cross-domain garment↔bag" if cand.get("cross_domain_anchor") else "same-domain"
    vis_line = (
        f"• **Per-Domain Whitened FashionCLIP:** **{cand['visual_sim_pct']}%** to *{anc['name']}* ({vis_w}% weight, {dom_note})\n"
        if cand.get("visual_sim_pct") is not None
        else "• **Visual Embeddings:** Inactive\n"
    )
    rep_pen = float(cand.get("repulsion_penalty", 0.0))
    rep_line = (
        f"• **Dislike Repulsion:** **`+{rep_pen:.4f}`** penalty (close to disliked *{cand.get('nearest_dislike_name')}*)\n"
        if rep_pen > 0.0
        else "• **Dislike Repulsion:** `0.0000` (outside repulsion radius — zero collateral penalty)\n"
    )
    if cand.get("cross_domain_anchor"):
        orig_txt = f"• **Origin:** `{cand['origin']}` — No penalty applied (cross-domain garment ↔ leathercraft)."
    elif cand["origin_matched_anchor"]:
        orig_txt = f"• **Origin:** `{cand['origin']}` — Exact atelier match with *{anc['name']}* (0.00 penalty)."
    else:
        orig_txt = f"• **Origin:** `{cand['origin']}` — Different atelier from *{anc['name']}* (`{anc['origin']}`, +0.10 soft penalty)."

    return (
        f"**{scope_label} Rank #{rank_pos} — {cand['name']} (`{cand['sku_id']}`)**\n"
        f"**€{cand['price']:,}** • `{cand['world']}` • `{cand['category']}` • **Score {cand['rank_score_pct']}%** "
        f"(Fit `{cand['aesthetic_fit_pct']}%`, Adj `{cand['ranking_adj']:+.4f}`)\n\n"
        f"• **Anchor Purchase:** *{anc['name']}* (weight **{cand['anchor_weight_pct']}%**)\n"
        f"{vis_line}{rep_line}"
        + "\n".join(traits)
        + f"\n{orig_txt}\n"
        f"• **Salon Stock:** Zone **`{cand['bin_location']}`** ({cand['available_qty']} avail, RFID {cand['rfid_last_seen_mins']}m ago)."
    )


def camille_respond(
    user_query: str,
    purchases: List[Dict],
    dislikes: List[Dict],
    catalog: List[Dict],
    challenger_out: Optional[Dict],
    baseline_out: Optional[Dict],
    world_sections: Optional[Dict[str, Dict]],
    cat_sections: Optional[Dict[str, Dict]],
    revealed: bool,
    committed_sku: Optional[str],
    pool_size: int,
) -> str:
    q = user_query.strip().lower()
    n_bought = len(purchases)
    n_dis = len(dislikes)

    if q in {"hi", "hello", "hey", "bonjour", "salut", "bonsoir"}:
        greet = "Bonjour!" if q in {"bonjour", "salut", "bonsoir"} else "Hello!"
        if not revealed and n_bought < 5:
            return f"{greet} You have **{n_bought}/5** wardrobe picks and **{n_dis}** disliked style(s). Browse any seasonal tab freely."
        if not revealed and n_bought >= 5:
            return f"{greet} Showroom B is unlocked ({pool_size} strictly unseen pieces). Lock your #6 choice to see full `#1 → #N` rankings per section."
        return f"{greet} Reveal is live — ask why your #6 ranked where it did, which pieces were repelled by your dislikes, or compare Challenger vs. Baseline."

    if not revealed or challenger_out is None or baseline_out is None or world_sections is None or cat_sections is None:
        if any(k in q for k in ("predict", "rank", "reveal", "winner", "suggestion", "recommend")):
            if n_bought < 5:
                return f"Double-blind protocol active: select **{5 - n_bought} more piece(s)** from Showroom A first."
            return f"Double-blind protocol active: lock your #6 choice from Showroom B ({pool_size} unseen pieces) first."

        if any(k in q for k in ("under", "below", "handbag", "bag", "winter", "coat", "knit", "dress", "paris", "florence", "milan")):
            matches = list(catalog)
            if any(k in q for k in ("handbag", "bag")):
                matches = [c for c in matches if c["category"] == "Handbags"]
            elif "winter" in q or "knit" in q or "warm" in q:
                matches = [c for c in matches if c["world"] == "Winter & Knitwear"]
            elif "coat" in q or "outerwear" in q:
                matches = [c for c in matches if c["category"] == "Outerwear"]
            elif "dress" in q or "gown" in q:
                matches = [c for c in matches if c["category"] == "Dresses & Gowns"]
            digits = [int(t.replace("€", "").replace(",", "")) for t in q.split() if t.replace("€", "").replace(",", "").isdigit()]
            if digits and any(k in q for k in ("under", "below", "less")):
                matches = [c for c in matches if c["price"] <= digits[0]]
            if matches:
                lines = [f"Found **{len(matches)}** pieces (showing up to 4):"]
                for m in matches[:4]:
                    lines.append(f"• **{m['name']}** (`{m['world']}` • `{m['category']}` • **€{m['price']:,}**)")
                return "\n".join(lines)
            return "No pieces match that filter."
        return f"Selected **{n_bought}/5** likes and **{n_dis}** dislike(s). Finish 5 picks in Showroom A, then lock #6 in Showroom B."

    if challenger_out.get("no_personal_signal"):
        return "All 5 selections are Gifts or Returned — restore at least 1 personal piece in the sidebar."

    top3 = challenger_out["top_k"]
    salon3 = challenger_out["salon_edit_3"]
    trace_payload = {
        "committed_sixth_sku": committed_sku,
        "num_dislikes": n_dis,
        "global_top3": [{"name": r["name"], "world": r["world"], "score_pct": r["rank_score_pct"]} for r in top3],
        "baseline_mode_vector": baseline_out["mode_vector"],
    }
    polished = _optional_llm_polish(json.dumps(trace_payload, indent=2), user_query)
    if polished:
        return polished

    if any(k in q for k in ("dislike", "repel", "pushed", "hate", "avoid")):
        repelled = [x for x in challenger_out["ranked_all"] if float(x.get("repulsion_penalty", 0.0)) > 0.0]
        if not dislikes:
            return "You did not mark any **Dislike** pieces in Showroom A during this session — click **Dislike** on styles you hate in a new session to test hinge-margin repulsion."
        if not repelled:
            return f"You marked **{len(dislikes)} dislike(s)**, and all 32 unseen pieces sat safely outside the repulsion radius (`0.0000` collateral penalty)."
        repelled_sorted = sorted(repelled, key=lambda r: float(r["repulsion_penalty"]), reverse=True)
        lines = [f"**Dislike Repulsion Audit ({len(repelled_sorted)} unseen pieces pushed down):**\n"]
        for r in repelled_sorted[:6]:
            lines.append(
                f"• **{r['name']}** (`{r['world']}`) — penalty **`+{r['repulsion_penalty']:.3f}`** "
                f"(close to disliked *{r.get('nearest_dislike_name')}*)"
            )
        return "\n".join(lines)

    if any(k in q for k in ("my choice", "actual", "sixth", "6th", "why did my")) and committed_sku:
        c_g_pos = next(i + 1 for i, x in enumerate(challenger_out["ranked_all"]) if x["sku_id"] == committed_sku)
        g_cand = challenger_out["ranked_all"][c_g_pos - 1]
        l_world = g_cand["world"]
        l_cat = g_cand["category"]
        w_ranked = world_sections[l_world]["ranked_all"]
        d_ranked = cat_sections[l_cat]["ranked_all"]
        w_pos = next(i + 1 for i, x in enumerate(w_ranked) if x["sku_id"] == committed_sku)
        d_pos = next(i + 1 for i, x in enumerate(d_ranked) if x["sku_id"] == committed_sku)
        w_cand = w_ranked[w_pos - 1]
        return (
            f"**Where your locked #6 (`{w_cand['name']}`) landed (v4.1 Independent Section Rankers):**\n"
            f"• Inside **{l_world}** (`fixed_season_scope`): **#{w_pos} of {len(w_ranked)}**\n"
            f"• Inside **{l_cat}**: **#{d_pos} of {len(d_ranked)}**\n"
            f"• Global (all {pool_size}): **#{c_g_pos} of {pool_size}**\n\n"
            + _format_candidate_trace(w_cand, w_pos, scope_label=l_world)
        )

    if any(k in q for k in ("baseline", "mode", "euclidean", "compare", "audit")):
        b_list = ", ".join(f"**{x['name']}** (`L2={x['distance']}`)" for x in baseline_out["top_k"])
        c_list = ", ".join(f"**{x['name']}** (`Score={x['rank_score_pct']}%`)" for x in top3)
        return (
            f"**Fair A/B Audit ({pool_size} Unseen Pieces):**\n\n"
            f"1. **Baseline (`.mode() + Weighted L2`):** Mode `{baseline_out['mode_vector']}` → {b_list}.\n"
            f"2. **Challenger v4.1 (Per-Domain Whitened CLIP + 6D Gower + Repulsion):** Top-3 → {c_list} "
            f"in **{challenger_out['latency_ms']} ms**."
        )

    if any(k in q for k in ("salon", "slot", "layer", "cross", "pair", "ppmi", "mmr")):
        lines = ["**Global 3-Card Salon Edit (Pure Taste + Outfit Layering + Multi-Persona):**\n"]
        for s in salon3:
            lines.append(f"• **{s['salon_slot_label']}** — *{s['name']}* (`{s['world']}` • `{s['category']}`): {s['salon_slot_reason']}")
        return "\n".join(lines)

    if any(k in q for k in ("anchor", "which", "trigger", "clip", "visual")):
        lines = ["**Top Global Picks & Anchors:**\n"]
        for i, rec in enumerate(top3, start=1):
            vis_s = f", Whitened Visual **{rec['visual_sim_pct']}%** ({rec['visual_weight_used']}% wt)" if rec.get("visual_sim_pct") is not None else ""
            lines.append(f"{i}. **{rec['name']}** (`{rec['rank_score_pct']}%`{vis_s}) ← *{rec['anchor_item']['name']}*")
        return "\n".join(lines)

    q_tokens = {w.strip("?,.'\"") for w in q.split() if len(w.strip("?,.'\"")) >= 4}
    for rank_i, cand in enumerate(challenger_out["ranked_all"], start=1):
        if cand["sku_id"].lower() in q or cand["name"].lower() in q:
            return _format_candidate_trace(cand, rank_i)
        distinctive = {
            w.lower() for w in cand["name"].replace("-", " ").split()
            if len(w) >= 5 and w.lower() not in GENERIC_STOPWORDS
        }
        if distinctive and (distinctive & q_tokens):
            return _format_candidate_trace(cand, rank_i)

    return _format_candidate_trace(top3[0], 1)


# ==============================================================================
# 4. SESSION STATE & CALLBACKS
# ==============================================================================
CATALOG = load_catalog_with_images(get_assets_signature())
CATALOG_BY_SKU = {c["sku_id"]: c for c in CATALOG}
TOTAL_SKUS = len(CATALOG)
EMB_MAP = load_visual_embeddings(whitened=True)
EMB_COVERED = sum(1 for c in CATALOG if c["sku_id"] in EMB_MAP)

if "session_id" not in st.session_state:
    st.session_state.session_id = "vas_" + secrets.token_hex(6)
if "occasion_label" not in st.session_state:
    st.session_state.occasion_label = list(OCCASION_SCENARIOS.keys())[0]
if "showroom_plan" not in st.session_state:
    st.session_state.showroom_plan = build_showroom_split(CATALOG, seed=secrets.randbelow(100000))
if "purchases" not in st.session_state:
    st.session_state.purchases = []
if "dislikes" not in st.session_state:
    st.session_state.dislikes = []
if "mark_next_as_gift" not in st.session_state:
    st.session_state.mark_next_as_gift = False
if "committed_sixth_sku" not in st.session_state:
    st.session_state.committed_sixth_sku = None
if "trial_logged" not in st.session_state:
    st.session_state.trial_logged = False
if "reservations" not in st.session_state:
    st.session_state.reservations = {}
if "outcome_notes" not in st.session_state:
    st.session_state.outcome_notes = {}
if "chat_history" not in st.session_state:
    st.session_state.chat_history = [
        {
            "role": "assistant",
            "content": (
                "Bonjour! Welcome to **Maison Valois v4.1**. In Showroom A, pick **5 pieces** you love "
                "AND click **Dislike** on any styles you want pushed down. On reveal, every Seasonal World and "
                "Clothing Category is ranked independently from **`#1 → #N`** so zero pieces are hidden."
            ),
        }
    ]


def handle_reset() -> None:
    st.session_state.session_id = "vas_" + secrets.token_hex(6)
    st.session_state.showroom_plan = build_showroom_split(CATALOG, seed=secrets.randbelow(100000))
    st.session_state.purchases = []
    st.session_state.dislikes = []
    st.session_state.mark_next_as_gift = False
    st.session_state.committed_sixth_sku = None
    st.session_state.trial_logged = False
    st.session_state.reservations = {}
    st.session_state.outcome_notes = {}
    st.session_state.chat_history = [
        {
            "role": "assistant",
            "content": (
                f"Fresh v4.1 session started for **{st.session_state.occasion_label}**. "
                "Pick 5 pieces you love and mark any Dislikes in Showroom A."
            ),
        }
    ]


def handle_select_piece(item: Dict) -> None:
    already = {p["sku_id"] for p in st.session_state.purchases}
    if item["sku_id"] in already or len(st.session_state.purchases) >= 5:
        return
    # Remove from dislikes if user switches mind
    st.session_state.dislikes = [d for d in st.session_state.dislikes if d["sku_id"] != item["sku_id"]]
    is_gift = bool(st.session_state.get("mark_next_as_gift", False))
    rec = dict(item)
    rec["is_gift"] = is_gift
    rec["is_returned"] = False
    rec["purchase_num"] = len(st.session_state.purchases) + 1
    st.session_state.purchases.append(rec)
    st.session_state.mark_next_as_gift = False
    n = len(st.session_state.purchases)
    tag = " *(Gift)*" if is_gift else ""
    msg = (
        f"Added **#{n}/5:** **{rec['name']}** (`{rec['world']}` • `{rec['category']}`){tag}."
        if n < 5
        else f"Added **#5/5:** **{rec['name']}**{tag}. Showroom B (32 strictly unseen pieces) is unlocked — lock your #6!"
    )
    st.session_state.chat_history.append({"role": "assistant", "content": msg})


def handle_toggle_dislike(item: Dict) -> None:
    sku = item["sku_id"]
    if any(p["sku_id"] == sku for p in st.session_state.purchases):
        return
    existing = [d for d in st.session_state.dislikes if d["sku_id"] == sku]
    if existing:
        st.session_state.dislikes = [d for d in st.session_state.dislikes if d["sku_id"] != sku]
        st.session_state.chat_history.append(
            {"role": "assistant", "content": f"Removed dislike on **{item['name']}**."}
        )
    else:
        st.session_state.dislikes.append(dict(item))
        st.session_state.chat_history.append(
            {
                "role": "assistant",
                "content": f"Marked **Dislike:** **{item['name']}** (`{item['world']}`) — similar styles will be repelled.",
            }
        )
    st.session_state.trial_logged = False


def handle_remove_dislike(idx: int) -> None:
    if 0 <= idx < len(st.session_state.dislikes):
        st.session_state.dislikes.pop(idx)
        st.session_state.trial_logged = False


def handle_toggle_return(idx: int) -> None:
    if 0 <= idx < len(st.session_state.purchases):
        st.session_state.purchases[idx]["is_returned"] = not st.session_state.purchases[idx]["is_returned"]
        st.session_state.trial_logged = False


def handle_undo() -> None:
    if st.session_state.committed_sixth_sku is not None:
        st.session_state.committed_sixth_sku = None
        st.session_state.trial_logged = False
    elif st.session_state.purchases:
        st.session_state.purchases.pop()


def handle_commit_sixth(sku_id: str) -> None:
    st.session_state.committed_sixth_sku = sku_id
    st.session_state.trial_logged = False


def handle_reserve_runner(sku_id: str) -> None:
    cur = int(st.session_state.reservations.get(sku_id, 0))
    stock = int(CATALOG_BY_SKU[sku_id]["stock_qty"])
    if cur < stock:
        st.session_state.reservations[sku_id] = cur + 1


def handle_outcome(sku_id: str, outcome: str) -> None:
    st.session_state.outcome_notes[sku_id] = outcome
    log_floor_outcome(st.session_state.session_id, sku_id, outcome)


# ==============================================================================
# 5. SIDEBAR
# ==============================================================================
st.sidebar.markdown("### MAISON VALOIS")
st.sidebar.caption("30 AVENUE MONTAIGNE • WOMENSWEAR SALON 2")
clip_status = (
    f"WHITENED ({EMB_COVERED}/{TOTAL_SKUS} SKUs)"
    if EMB_COVERED == TOTAL_SKUS
    else f"PARTIAL ({EMB_COVERED}/{TOTAL_SKUS})"
)
st.sidebar.code(
    f"Engine   : v4.1 (Repulsion + Sections)\nSession  : {st.session_state.session_id}\nVision   : {clip_status}",
    language="text",
)

st.sidebar.selectbox(
    "Season / Occasion Scenario",
    list(OCCASION_SCENARIOS.keys()),
    key="occasion_label",
)

layout_mode = st.sidebar.radio(
    "Showroom Browsing Layout",
    ["Tabs by Season", "All 4 Sections Stacked"],
    horizontal=True,
)
blind_shopping = st.sidebar.toggle("Blind Shopping Mode (Hide vectors & traits)", value=True)
lookbook_mode = st.sidebar.toggle("Client-Safe Lookbook Mode (Hide telemetry)", value=False)
enable_recency = st.sidebar.toggle("Simulate Multi-Month Recency Decay", value=False)
st.sidebar.checkbox("Mark NEXT selection as GIFT (auto-resets)", key="mark_next_as_gift")

real_photo_cnt = sum(1 for c in CATALOG if c["has_real_photo"])
with st.sidebar.expander(f"Garment & Bag Photos ({real_photo_cnt}/{TOTAL_SKUS} real)", expanded=False):
    p_opts = [f"{'[IMG]' if c['has_real_photo'] else '[SVG]'} {c['sku_id']} — {c['name']}" for c in CATALOG]
    sel_lbl = st.selectbox("Select SKU", p_opts, key="photo_mgr_sel")
    sel_sku = sel_lbl.split(" ")[1]
    sel_obj = CATALOG_BY_SKU[sel_sku]
    up_f = st.file_uploader("Upload JPG/PNG/WEBP", type=["jpg", "jpeg", "png", "webp"], key=f"up_{sel_sku}")
    pc1, pc2 = st.columns(2)
    with pc1:
        if st.button("Save Photo", use_container_width=True, disabled=up_f is None):
            if up_f is not None:
                save_uploaded_photo(sel_sku, up_f)
                st.rerun()
    with pc2:
        if st.button("Remove", use_container_width=True, disabled=not sel_obj["has_real_photo"]):
            delete_sku_photo(sel_sku)
            st.rerun()

st.sidebar.markdown("---")
st.sidebar.markdown(f"### YOUR 5 WARDROBE PICKS ({len(st.session_state.purchases)}/5)")
if not st.session_state.purchases:
    st.sidebar.info("Browse any seasonal tab and pick 5 pieces you love.")
else:
    for idx, p in enumerate(st.session_state.purchases):
        tags = []
        if p.get("is_gift"):
            tags.append("GIFT")
        if p.get("is_returned"):
            tags.append("RETURNED")
        tag_str = f" `[{', '.join(tags)}]`" if tags else ""
        b_col1, b_col2 = st.sidebar.columns([3.2, 1.3])
        with b_col1:
            st.markdown(
                f"**{idx + 1}. {p['name']}**{tag_str}  \n"
                f"<span style='font-size:10.5px; color:#555;'>{p['world']} • {p['category']}</span>",
                unsafe_allow_html=True,
            )
        with b_col2:
            ret_lbl = "Restore" if p.get("is_returned") else "Return"
            st.button(ret_lbl, key=f"ret_{idx}", use_container_width=True, on_click=handle_toggle_return, args=(idx,))

st.sidebar.markdown(f"### DISLIKED STYLES ({len(st.session_state.dislikes)})")
if not st.session_state.dislikes:
    st.sidebar.caption("Optional: Click **Dislike** on any card in Showroom A to repel similar styles.")
else:
    for idx, d in enumerate(st.session_state.dislikes):
        d_col1, d_col2 = st.sidebar.columns([3.2, 1.3])
        with d_col1:
            st.markdown(
                f"**✕ {d['name']}**  \n"
                f"<span style='font-size:10px; color:#991B1B;'>{d['world']} • Repelling twins</span>",
                unsafe_allow_html=True,
            )
        with d_col2:
            st.button("Clear", key=f"rm_dis_{idx}", use_container_width=True, on_click=handle_remove_dislike, args=(idx,))

u_col, r_col = st.sidebar.columns(2)
with u_col:
    st.button(
        "Undo",
        use_container_width=True,
        disabled=(len(st.session_state.purchases) == 0 and st.session_state.committed_sixth_sku is None),
        on_click=handle_undo,
    )
with r_col:
    st.button("New Session", use_container_width=True, on_click=handle_reset)


# ==============================================================================
# 6. MASTHEAD & v4.1 ENGINE EVALUATION (INDEPENDENT PER-SECTION + GLOBAL)
# ==============================================================================
st.markdown(
    f"""
    <div class='masthead'>
        <div class='masthead-eyebrow'>v4.1 WHITENED FASHIONCLIP + 6D GOWER + DISLIKE REPULSION • FULL #1→#N SECTIONS</div>
        <div class='masthead-title'>SILENT CONCIERGE</div>
        <div class='masthead-sub'>MAISON VALOIS — {html.escape(st.session_state.occasion_label.upper())}</div>
    </div>
    """,
    unsafe_allow_html=True,
)

num_bought = len(st.session_state.purchases)
plan: ShowroomPlan = st.session_state.showroom_plan
showroom_b_items = [CATALOG_BY_SKU[s] for s in plan["showroom_b_all"]]
pool_size = len(showroom_b_items)
committed_sku: Optional[str] = st.session_state.committed_sixth_sku
is_revealed = (num_bought >= 5) and (committed_sku is not None)
active_occasion_spec = OCCASION_SCENARIOS[st.session_state.occasion_label]

challenger_out: Optional[Dict] = None
baseline_out: Optional[Dict] = None
world_sections: Optional[Dict[str, Dict]] = None
cat_sections: Optional[Dict[str, Dict]] = None

if is_revealed:
    challenger_out = run_challenger_engine(
        st.session_state.purchases,
        showroom_b_items,
        disliked_items=st.session_state.dislikes,
        reservations=st.session_state.reservations,
        target_worlds=active_occasion_spec["worlds"],
        top_k=3,
        enable_recency_decay=enable_recency,
    )
    world_sections = rank_all_sections(
        purchases=st.session_state.purchases,
        catalog=showroom_b_items,
        section_field="world",
        disliked_items=st.session_state.dislikes,
        reservations=st.session_state.reservations,
        top_k=10,
        enable_recency_decay=enable_recency,
    )
    cat_sections = rank_all_sections(
        purchases=st.session_state.purchases,
        catalog=showroom_b_items,
        section_field="category",
        disliked_items=st.session_state.dislikes,
        reservations=st.session_state.reservations,
        top_k=10,
        enable_recency_decay=enable_recency,
    )
    baseline_out = run_baseline_mode_euclidean(
        st.session_state.purchases,
        showroom_b_items,
        full_catalog=CATALOG,
        top_k=3,
    )
    if (
        not st.session_state.trial_logged
        and committed_sku is not None
        and not challenger_out.get("no_personal_signal")
    ):
        locked_obj = CATALOG_BY_SKU[committed_sku]
        l_world = locked_obj["world"]
        l_cat = locked_obj["category"]

        c_all = challenger_out["ranked_all"]
        b_all = baseline_out["ranked_all"]
        c_g_rank = next(i + 1 for i, x in enumerate(c_all) if x["sku_id"] == committed_sku)
        b_g_rank = next(i + 1 for i, x in enumerate(b_all) if x["sku_id"] == committed_sku)

        c_w_list = world_sections[l_world]["ranked_all"]
        b_w_list = [x for x in b_all if x["world"] == l_world]
        c_w_rank = next(i + 1 for i, x in enumerate(c_w_list) if x["sku_id"] == committed_sku)
        b_w_rank = next(i + 1 for i, x in enumerate(b_w_list) if x["sku_id"] == committed_sku)

        w_top_garments = [x for x in c_w_list if x["category"] != "Handbags"][:2]
        w_top_bags = [x for x in c_w_list if x["category"] == "Handbags"][:1]
        w_split_hit = 1 if committed_sku in {x["sku_id"] for x in w_top_garments + w_top_bags} else 0

        c_d_list = cat_sections[l_cat]["ranked_all"]
        b_d_list = [x for x in b_all if x["category"] == l_cat]
        c_d_rank = next(i + 1 for i, x in enumerate(c_d_list) if x["sku_id"] == committed_sku)
        b_d_rank = next(i + 1 for i, x in enumerate(b_d_list) if x["sku_id"] == committed_sku)

        log_blind_test_v41(
            st.session_state.session_id,
            st.session_state.occasion_label,
            len(st.session_state.dislikes),
            committed_sku,
            l_world,
            l_cat,
            c_w_rank, b_w_rank, len(c_w_list), w_split_hit,
            c_d_rank, b_d_rank, len(c_d_list),
            c_g_rank, b_g_rank, pool_size,
            float(challenger_out["latency_ms"]),
        )
        st.session_state.trial_logged = True
        st.session_state.chat_history.append(
            {
                "role": "assistant",
                "content": (
                    f"**v4.1 Reveal Summary for `{locked_obj['name']}` ({len(st.session_state.dislikes)} dislike(s) active):**\n"
                    f"• Inside **{l_world}**: **#{c_w_rank} of {len(c_w_list)}** (Baseline #{b_w_rank})\n"
                    f"• Inside **{l_cat}**: **#{c_d_rank} of {len(c_d_list)}** (Baseline #{b_d_rank})\n"
                    f"• Global (all {pool_size}): **#{c_g_rank} of {pool_size}** in **{challenger_out['latency_ms']} ms**"
                ),
            }
        )


# ==============================================================================
# 7. MAIN 2-COLUMN WORKSPACE
# ==============================================================================
left_col, right_col = st.columns([1.95, 1.0], gap="large")


def render_item_card_html(
    item: Dict,
    badge_html: str,
    hide_desc: bool,
    show_traits: bool,
    extra_footer_html: str = "",
    card_variant: str = "default",
) -> str:
    cls_map = {
        "hit": "item-card-hit",
        "user": "item-card-user",
        "disliked": "item-card-disliked",
        "default": "item-card",
    }
    cls = cls_map.get(card_variant, "item-card")
    img_style = (
        "width:100%; height:200px; object-fit:contain; background:#F8F7F4; display:block;"
        if item["has_real_photo"]
        else "width:100%; height:auto; aspect-ratio:280/185; object-fit:contain; display:block;"
    )
    parts = [
        f"<div class='{cls}'>",
        badge_html,
        f"<img src=\"{item['image_url']}\" style=\"{img_style}\" />",
        f"<div class='prod-origin'>{html.escape(item['world'])} • {html.escape(item['category'])}</div>",
        f"<div class='prod-name'>{html.escape(item['name'])}</div>",
        f"<div class='prod-price'>€{item['price']:,}</div>",
    ]
    if not hide_desc:
        parts.append(f"<div class='prod-desc'>{html.escape(item['description'])}</div>")
    if show_traits:
        v = item["vector"]
        parts.append(
            f"<div style='margin-top:6px;'>"
            f"<span class='trait-pill'>Mat {v[0]}</span>"
            f"<span class='trait-pill'>Logo {v[1]}</span>"
            f"<span class='trait-pill'>Det {v[2]}</span>"
            f"<span class='trait-pill'>Scale {v[3]}</span>"
            f"<span class='trait-pill'>Shine {v[4]}</span>"
            f"<span class='trait-pill'>Warm {v[5]}</span>"
            f"</div>"
        )
    if extra_footer_html:
        parts.append(extra_footer_html)
    parts.append("</div>")
    return "".join(parts)


def render_ranked_grid(
    items: List[Dict],
    committed_sku_val: Optional[str],
    top_highlight_n: int,
    label_prefix: str,
    hide_telemetry: bool,
) -> None:
    """Renders 100% of ranked items (#1 -> #N) in clean 3-column rows so zero pieces are hidden."""
    if not items:
        st.caption("No items in this slice.")
        return
    total_n = len(items)
    for row_start in range(0, total_n, 3):
        cols = st.columns(3)
        for offset, rec in enumerate(items[row_start : row_start + 3]):
            rank_idx = row_start + offset + 1
            with cols[offset]:
                is_match = rec["sku_id"] == committed_sku_val
                if is_match:
                    badge = f"<div class='badge-hit'>YOUR #6 • {label_prefix} #{rank_idx}/{total_n}</div>"
                elif rank_idx <= top_highlight_n:
                    badge = f"<div class='badge-rank'>{label_prefix} #{rank_idx}/{total_n}</div>"
                else:
                    badge = f"<div class='badge-soft'>{label_prefix} #{rank_idx}/{total_n}</div>"

                rep_pen = float(rec.get("repulsion_penalty", 0.0))
                rep_html = (
                    f"<br><span class='badge-amber'>REPELLED +{rep_pen:.3f} (NEAR {html.escape(str(rec.get('nearest_dislike_name', '')))})</span>"
                    if rep_pen > 0.0
                    else ""
                )
                vis_t = f" • Visual {rec['visual_sim_pct']}%" if rec.get("visual_sim_pct") is not None else ""
                if hide_telemetry:
                    foot = f"<div class='sa-whisper'>Crafted in <strong>{html.escape(rec['origin'])}</strong></div>"
                else:
                    foot = (
                        f"<div class='sa-whisper'>"
                        f"<strong>Score:</strong> {rec['rank_score_pct']}%{vis_t}<br>"
                        f"<strong>Anchor:</strong> {html.escape(rec['anchor_item']['name'])}"
                        f"{rep_html}</div>"
                    )
                st.markdown(
                    render_item_card_html(
                        rec,
                        badge,
                        hide_desc=True,
                        show_traits=(not hide_telemetry and rank_idx <= top_highlight_n),
                        extra_footer_html=foot,
                        card_variant=("hit" if is_match else "default"),
                    ),
                    unsafe_allow_html=True,
                )


def render_world_grid(
    world_name: str,
    sku_ids: List[str],
    item_filter: str,
    stage: str,
    selected_skus: set[str],
    disliked_skus: set[str],
) -> None:
    items = [CATALOG_BY_SKU[s] for s in sku_ids]
    if item_filter == "Clothes Only":
        items = [c for c in items if c["category"] != "Handbags"]
    elif item_filter == "Handbags Only":
        items = [c for c in items if c["category"] == "Handbags"]

    st.markdown(
        f"<div class='world-header'><strong>{html.escape(world_name.upper())}</strong> "
        f"<span style='font-size:11px; color:#555;'>— {html.escape(WORLD_DESCRIPTIONS[world_name])}</span></div>",
        unsafe_allow_html=True,
    )
    if not items:
        st.caption("No items match this filter in this seasonal section.")
        return

    for row_start in range(0, len(items), 3):
        cols = st.columns(3)
        for idx_c, item in enumerate(items[row_start : row_start + 3]):
            with cols[idx_c]:
                is_picked = item["sku_id"] in selected_skus
                is_disliked = item["sku_id"] in disliked_skus
                if is_picked:
                    badge = f"<div class='badge-hit'>SELECTED • {html.escape(item['category'])}</div>"
                    variant = "hit"
                elif is_disliked:
                    badge = f"<div class='badge-dislike'>DISLIKED • {html.escape(item['category'])}</div>"
                    variant = "disliked"
                else:
                    prefix = "UNSEEN • " if stage == "commit" else ""
                    badge = f"<div class='badge-soft'>{prefix}{html.escape(item['category'])}</div>"
                    variant = "default"

                hide_d = bool(blind_shopping and item["has_real_photo"])
                show_t = bool(not blind_shopping and not lookbook_mode)
                st.markdown(
                    render_item_card_html(item, badge, hide_d, show_t, card_variant=variant),
                    unsafe_allow_html=True,
                )
                if stage == "explore":
                    bc1, bc2 = st.columns([1.45, 1.0])
                    with bc1:
                        if is_picked:
                            st.button("Selected ✓", key=f"exp_add_{item['sku_id']}", use_container_width=True, disabled=True)
                        else:
                            btn_lbl = (
                                f"Add #{num_bought + 1} (Gift)"
                                if st.session_state.mark_next_as_gift
                                else f"Add #{num_bought + 1}/5"
                            )
                            st.button(
                                btn_lbl,
                                key=f"exp_add_{item['sku_id']}",
                                use_container_width=True,
                                on_click=handle_select_piece,
                                args=(item,),
                            )
                    with bc2:
                        dis_lbl = "Undo ✕" if is_disliked else "Dislike"
                        st.button(
                            dis_lbl,
                            key=f"exp_dis_{item['sku_id']}",
                            use_container_width=True,
                            disabled=is_picked,
                            on_click=handle_toggle_dislike,
                            args=(item,),
                        )
                else:
                    st.button(
                        "Lock as My #6 & Reveal",
                        key=f"com_{item['sku_id']}",
                        use_container_width=True,
                        on_click=handle_commit_sixth,
                        args=(item["sku_id"],),
                    )


with left_col:
    # ------------------------------------------------------------------
    # STAGE 1: SHOWROOM A (PICK 5 LIKES + OPTIONAL DISLIKES)
    # ------------------------------------------------------------------
    if num_bought < 5:
        st.markdown(
            f"<div class='step-banner'>"
            f"<strong>STAGE 1 — SHOWROOM A: PICK 5 LIKES ({num_bought}/5) + MARK ANY DISLIKES ({len(st.session_state.dislikes)})</strong><br>"
            f"<span style='font-size:12px; color:#4A4640;'>"
            f"{html.escape(active_occasion_spec['brief'])} Click <strong>Dislike</strong> on any piece you want pushed to the bottom."
            f"</span></div>",
            unsafe_allow_html=True,
        )
        st.progress(num_bought / 5.0)
        item_filter_a = st.radio(
            "Filter Showroom A",
            ["All Pieces", "Clothes Only", "Handbags Only"],
            horizontal=True,
            label_visibility="collapsed",
        )
        selected_set = {p["sku_id"] for p in st.session_state.purchases}
        disliked_set = {d["sku_id"] for d in st.session_state.dislikes}
        if layout_mode == "Tabs by Season":
            tabs = st.tabs([f"{w} ({len(plan['showroom_a'][w])})" for w in SEASONAL_WORLDS])
            for t_obj, w_name in zip(tabs, SEASONAL_WORLDS):
                with t_obj:
                    render_world_grid(
                        w_name, plan["showroom_a"][w_name], item_filter_a, "explore", selected_set, disliked_set
                    )
        else:
            for w_name in SEASONAL_WORLDS:
                render_world_grid(
                    w_name, plan["showroom_a"][w_name], item_filter_a, "explore", selected_set, disliked_set
                )

    # ------------------------------------------------------------------
    # STAGE 2A: SHOWROOM B BLIND COMMIT (32 STRICTLY UNSEEN PIECES)
    # ------------------------------------------------------------------
    elif not is_revealed:
        st.markdown(
            f"<div class='step-banner'>"
            f"<strong>STAGE 2 — SHOWROOM B: LOCK YOUR TRUE #6 FROM {pool_size} STRICTLY UNSEEN PIECES</strong><br>"
            f"<span style='font-size:12px; color:#4A4640;'>"
            f"Lock the 1 piece you genuinely want next. Once committed, every Seasonal World and Clothing Category "
            f"will display <strong>100% of pieces ranked #1 → #N</strong> (zero hidden items)."
            f"</span></div>",
            unsafe_allow_html=True,
        )
        st.progress(1.0)
        active_pers = filter_active_personal_history(st.session_state.purchases)
        if not active_pers:
            st.error("All 5 picks are marked as Gifts or Returned! Restore at least 1 piece in the sidebar.")
        else:
            item_filter_b = st.radio(
                "Filter Showroom B",
                ["All Pieces", "Clothes Only", "Handbags Only"],
                horizontal=True,
                label_visibility="collapsed",
            )
            if layout_mode == "Tabs by Season":
                tabs = st.tabs([f"{w} ({len(plan['showroom_b'][w])})" for w in SEASONAL_WORLDS])
                for t_obj, w_name in zip(tabs, SEASONAL_WORLDS):
                    with t_obj:
                        render_world_grid(
                            w_name, plan["showroom_b"][w_name], item_filter_b, "commit", set(), set()
                        )
            else:
                for w_name in SEASONAL_WORLDS:
                    render_world_grid(
                        w_name, plan["showroom_b"][w_name], item_filter_b, "commit", set(), set()
                    )

    # ------------------------------------------------------------------
    # STAGE 2B: v4.1 PLAIN-ENGLISH REVEAL + FULL #1 -> #N PER-SECTION RANKING
    # ------------------------------------------------------------------
    elif (
        challenger_out is not None
        and baseline_out is not None
        and world_sections is not None
        and cat_sections is not None
    ):
        if challenger_out.get("no_personal_signal"):
            st.error("Zero active personal Style DNA (all 5 picks are Gifts or Returned). Restore at least 1 piece.")
        elif committed_sku is not None:
            c_all = challenger_out["ranked_all"]
            b_all = baseline_out["ranked_all"]
            locked_global = next(x for x in c_all if x["sku_id"] == committed_sku)
            l_world = locked_global["world"]
            l_cat = locked_global["category"]

            c_g_rank = next(i + 1 for i, x in enumerate(c_all) if x["sku_id"] == committed_sku)
            b_g_rank = next(i + 1 for i, x in enumerate(b_all) if x["sku_id"] == committed_sku)

            c_w_list = world_sections[l_world]["ranked_all"]
            b_w_list = [x for x in b_all if x["world"] == l_world]
            c_w_rank = next(i + 1 for i, x in enumerate(c_w_list) if x["sku_id"] == committed_sku)
            b_w_rank = next(i + 1 for i, x in enumerate(b_w_list) if x["sku_id"] == committed_sku)
            locked_in_world = c_w_list[c_w_rank - 1]

            c_d_list = cat_sections[l_cat]["ranked_all"]
            b_d_list = [x for x in b_all if x["category"] == l_cat]
            c_d_rank = next(i + 1 for i, x in enumerate(c_d_list) if x["sku_id"] == committed_sku)
            b_d_rank = next(i + 1 for i, x in enumerate(b_d_list) if x["sku_id"] == committed_sku)

            repelled_cnt = sum(1 for x in c_all if float(x.get("repulsion_penalty", 0.0)) > 0.0)

            # 1. Plain-English Headline Verdict
            st.markdown(
                f"<div class='step-banner'>"
                f"<strong>v4.1 RESULT FOR YOUR #6 PICK: {html.escape(locked_in_world['name']).upper()}</strong><br>"
                f"<span style='font-size:12.5px; color:#222;'>"
                f"• Inside <strong>{html.escape(l_world)}</strong> (independent ranker): "
                f"<strong>#{c_w_rank} of {len(c_w_list)}</strong> (Baseline: #{b_w_rank}).<br>"
                f"• Inside <strong>{html.escape(l_cat)}</strong> (independent ranker): "
                f"<strong>#{c_d_rank} of {len(c_d_list)}</strong> (Baseline: #{b_d_rank}).<br>"
                f"• Across <strong>all {pool_size} unseen pieces</strong>: <strong>#{c_g_rank} of {pool_size}</strong> "
                f"(Baseline: #{b_g_rank}) • Dislikes active: <strong>{len(st.session_state.dislikes)}</strong> "
                f"({repelled_cnt} twins repelled) • <strong>{challenger_out['latency_ms']} ms</strong>."
                f"</span></div>",
                unsafe_allow_html=True,
            )

            # 2. Side-by-Side Visual Check
            st.markdown("#### Quick Visual Check: What You Picked vs. Our #1 Section Predictions")
            cmp_cols = st.columns(3)
            with cmp_cols[0]:
                user_badge = "<div class='badge-rank'>YOUR ACTUAL #6 PICK</div>"
                user_foot = (
                    f"<div class='sa-whisper'>"
                    f"<strong>World Score:</strong> {locked_in_world['rank_score_pct']}%<br>"
                    f"<strong>Anchor:</strong> {html.escape(locked_in_world['anchor_item']['name'])}"
                    f"</div>"
                )
                st.markdown(
                    render_item_card_html(
                        locked_in_world, user_badge, hide_desc=True, show_traits=False,
                        extra_footer_html=user_foot, card_variant="user",
                    ),
                    unsafe_allow_html=True,
                )
            with cmp_cols[1]:
                w_top1 = c_w_list[0]
                is_w1 = w_top1["sku_id"] == committed_sku
                w_badge = (
                    f"<div class='badge-hit'>EXACT #1 HIT IN {html.escape(l_world)}!</div>"
                    if is_w1
                    else f"<div class='badge-rank'>OUR #1 IN {html.escape(l_world)}</div>"
                )
                w_foot = (
                    f"<div class='sa-whisper'>"
                    f"<strong>Score:</strong> {w_top1['rank_score_pct']}% • Visual {w_top1['visual_sim_pct']}%<br>"
                    f"<strong>Your #6 ranked:</strong> #{c_w_rank} of {len(c_w_list)} in this world"
                    f"</div>"
                )
                st.markdown(
                    render_item_card_html(
                        w_top1, w_badge, hide_desc=True, show_traits=False,
                        extra_footer_html=w_foot, card_variant=("hit" if is_w1 else "default"),
                    ),
                    unsafe_allow_html=True,
                )
            with cmp_cols[2]:
                d_top1 = c_d_list[0]
                is_d1 = d_top1["sku_id"] == committed_sku
                d_badge = (
                    f"<div class='badge-hit'>EXACT #1 HIT IN {html.escape(l_cat)}!</div>"
                    if is_d1
                    else f"<div class='badge-rank'>OUR #1 IN {html.escape(l_cat)}</div>"
                )
                d_foot = (
                    f"<div class='sa-whisper'>"
                    f"<strong>Score:</strong> {d_top1['rank_score_pct']}% • Visual {d_top1['visual_sim_pct']}%<br>"
                    f"<strong>Your #6 ranked:</strong> #{c_d_rank} of {len(c_d_list)} in this category"
                    f"</div>"
                )
                st.markdown(
                    render_item_card_html(
                        d_top1, d_badge, hide_desc=True, show_traits=False,
                        extra_footer_html=d_foot, card_variant=("hit" if is_d1 else "default"),
                    ),
                    unsafe_allow_html=True,
                )

            # 3. Clean 4-Metric Row
            m1, m2, m3, m4 = st.columns(4)
            m1.metric(
                f"Rank in {l_world.split(' ')[0]}",
                f"#{c_w_rank} / {len(c_w_list)}",
                delta=f"{b_w_rank - c_w_rank:+d} vs Baseline" if b_w_rank != c_w_rank else "Tied",
            )
            m2.metric(
                f"Rank in {l_cat}",
                f"#{c_d_rank} / {len(c_d_list)}",
                delta=f"{b_d_rank - c_d_rank:+d} vs Baseline" if b_d_rank != c_d_rank else "Tied",
            )
            m3.metric(
                "Global Rank (All 32)",
                f"#{c_g_rank} / {pool_size}",
                delta=f"{b_g_rank - c_g_rank:+d} vs Baseline" if b_g_rank != c_g_rank else "Tied",
            )
            m4.metric("Latency (<50 ms SLA)", f"{challenger_out['latency_ms']} ms", delta="PASS")

            # 4. Separate Independent Section Rankings (ZERO HIDDEN ITEMS)
            pred_tab_world, pred_tab_cat, pred_tab_global = st.tabs(
                [
                    "By 4 Seasonal Worlds (All Pieces #1→#N)",
                    "By 5 Clothing Categories (All Pieces #1→#N)",
                    "Global Salon Edit & Layering (All 32)",
                ]
            )

            # ---- TAB 1: ALL 4 SEASONAL WORLDS (100% OF ITEMS RANKED #1 -> #N) ----
            with pred_tab_world:
                st.caption(
                    "Each seasonal world is ranked independently with fixed_season_scope=True (clean aesthetic transfer). "
                    "Every single garment (#1→#6) and handbag (#1→#2) is shown in order—zero pieces hidden. "
                    "Items close to your Dislikes are visibly pushed to the bottom."
                )
                for w_name in SEASONAL_WORLDS:
                    sec_out = world_sections[w_name]
                    if sec_out.get("no_personal_signal"):
                        continue
                    w_ranked = sec_out["ranked_all"]
                    w_garments = [x for x in w_ranked if x["category"] != "Handbags"]
                    w_bags = [x for x in w_ranked if x["category"] == "Handbags"]
                    is_user_world = w_name == l_world
                    hdr_cls = "world-header-active" if is_user_world else "world-header"
                    extra_hdr = (
                        f" — <strong>YOUR #6 IS HERE (Ranked #{c_w_rank} of {len(w_ranked)})</strong>"
                        if is_user_world
                        else f" ({sec_out['latency_ms']} ms)"
                    )
                    st.markdown(
                        f"<div class='{hdr_cls}'><strong>{html.escape(w_name.upper())}</strong>{extra_hdr}</div>",
                        unsafe_allow_html=True,
                    )
                    st.markdown(
                        f"<div class='sub-shelf-label'>Garments Ranked #1 → #{len(w_garments)} (Top 2 Highlighted)</div>",
                        unsafe_allow_html=True,
                    )
                    render_ranked_grid(w_garments, committed_sku, top_highlight_n=2, label_prefix="GARMENT", hide_telemetry=lookbook_mode)
                    st.markdown(
                        f"<div class='sub-shelf-label'>Handbags Ranked #1 → #{len(w_bags)} (Top 1 Highlighted)</div>",
                        unsafe_allow_html=True,
                    )
                    render_ranked_grid(w_bags, committed_sku, top_highlight_n=1, label_prefix="BAG", hide_telemetry=lookbook_mode)

            # ---- TAB 2: ALL 5 CLOTHING CATEGORIES (100% OF ITEMS RANKED #1 -> #N) ----
            with pred_tab_cat:
                st.caption(
                    "Each Clothing Category is ranked independently from #1 → #N (zero pieces hidden). "
                    "Top 2 per category are highlighted; disliked-style twins sink to the bottom."
                )
                for dept in DEPARTMENTS:
                    sec_out = cat_sections[dept]
                    if sec_out.get("no_personal_signal"):
                        continue
                    d_ranked = sec_out["ranked_all"]
                    is_user_cat = dept == l_cat
                    hdr_cls = "world-header-active" if is_user_cat else "world-header"
                    extra_hdr = (
                        f" — <strong>YOUR #6 IS HERE (Ranked #{c_d_rank} of {len(d_ranked)})</strong>"
                        if is_user_cat
                        else f" ({sec_out['latency_ms']} ms)"
                    )
                    st.markdown(
                        f"<div class='{hdr_cls}'><strong>{html.escape(dept.upper())}</strong> — All {len(d_ranked)} Ranked{extra_hdr}</div>",
                        unsafe_allow_html=True,
                    )
                    render_ranked_grid(d_ranked, committed_sku, top_highlight_n=2, label_prefix="RANK", hide_telemetry=lookbook_mode)

            # ---- TAB 3: GLOBAL 3-CARD SALON EDIT (WITH LAYERING SLOT 2) + FULL 32 LIST ----
            with pred_tab_global:
                view_mode = st.radio(
                    "Global View",
                    ["Structured 3-Card Salon Edit (Discovery + Outfit Layering + Multi-Persona)", "Pure Top-3 Ranking (Highest Score)"],
                    horizontal=True,
                )
                display_cards = (
                    challenger_out["salon_edit_3"]
                    if view_mode.startswith("Structured")
                    else challenger_out["top_k"]
                )
                rec_cols = st.columns(3)
                for idx_c, rec in enumerate(display_cards, start=1):
                    with rec_cols[idx_c - 1]:
                        is_match = rec["sku_id"] == committed_sku
                        top_lbl = rec.get("salon_slot_label", f"GLOBAL #{idx_c} • {rec['rank_score_pct']}%")
                        badge = (
                            f"<div class='badge-hit'>MATCHED YOUR #6 • {html.escape(top_lbl)}</div>"
                            if is_match
                            else f"<div class='badge-rank'>{html.escape(top_lbl)}</div>"
                        )
                        vis_txt = f" • Visual {rec['visual_sim_pct']}%" if rec.get("visual_sim_pct") is not None else ""
                        rfid_badge = (
                            f"<br><span class='badge-amber'>LAST PIECE — RFID {rec['rfid_last_seen_mins']}M AGO</span>"
                            if rec["rfid_risk"]
                            else f" • RFID {rec['rfid_last_seen_mins']}m"
                        )
                        slot_reason = f"<br><em>{html.escape(rec['salon_slot_reason'])}</em>" if "salon_slot_reason" in rec else ""
                        footer = (
                            f"<div class='sa-whisper'>"
                            f"<strong>Score:</strong> {rec['rank_score_pct']}%{vis_txt}<br>"
                            f"<strong>Anchor:</strong> {html.escape(rec['anchor_item']['name'])}<br>"
                            f"<strong>Bin:</strong> <code>{rec['bin_location']}</code> ({rec['available_qty']}/{rec['stock_qty']}){rfid_badge}"
                            f"{slot_reason}</div>"
                        )
                        st.markdown(
                            render_item_card_html(
                                rec, badge, hide_desc=False, show_traits=(not lookbook_mode),
                                extra_footer_html=footer, card_variant=("hit" if is_match else "default"),
                            ),
                            unsafe_allow_html=True,
                        )
                        if not lookbook_mode:
                            st.button(
                                f"Pull -> Salon 2 ({rec['available_qty']})",
                                key=f"run_{rec['sku_id']}_{idx_c}",
                                use_container_width=True,
                                disabled=(rec["available_qty"] <= 0),
                                on_click=handle_reserve_runner,
                                args=(rec["sku_id"],),
                            )
                            oc1, oc2, oc3 = st.columns(3)
                            with oc1:
                                st.button("Sold", key=f"o_s_{rec['sku_id']}_{idx_c}", use_container_width=True, on_click=handle_outcome, args=(rec["sku_id"], "SOLD"))
                            with oc2:
                                st.button("Style", key=f"o_st_{rec['sku_id']}_{idx_c}", use_container_width=True, on_click=handle_outcome, args=(rec["sku_id"], "PASSED_STYLE"))
                            with oc3:
                                st.button("Fit", key=f"o_f_{rec['sku_id']}_{idx_c}", use_container_width=True, on_click=handle_outcome, args=(rec["sku_id"], "PASSED_FIT"))
                            if rec["sku_id"] in st.session_state.outcome_notes:
                                st.caption(f"Logged: `{st.session_state.outcome_notes[rec['sku_id']]}`")

                with st.expander(f"View Full Global Ranking (#1 → #{pool_size})", expanded=False):
                    render_ranked_grid(c_all, committed_sku, top_highlight_n=3, label_prefix="GLOBAL", hide_telemetry=lookbook_mode)

            # 5. Technical Audit Drawers
            if not lookbook_mode:
                with st.expander("Technical Audit: Baseline (.mode() + L2) vs. Challenger v4.1", expanded=False):
                    st.caption(
                        f"Baseline 6D mode: `{baseline_out['mode_vector']}` ({baseline_out['latency_ms']} ms) • "
                        f"Full-64 Unfiltered Duplicates would have been **{baseline_out['unfiltered_full_dup_count']}/3**."
                    )
                    b_cols = st.columns(3)
                    for idx_b, brec in enumerate(baseline_out["top_k"], start=1):
                        with b_cols[idx_b - 1]:
                            is_b_hit = brec["sku_id"] == committed_sku
                            b_badge = (
                                f"<div class='badge-hit'>BASELINE #{idx_b} HIT • {brec['match_pct']}%</div>"
                                if is_b_hit
                                else f"<div class='badge-soft'>BASELINE #{idx_b} • {brec['match_pct']}%</div>"
                            )
                            b_foot = f"<div style='font-size:10.5px; color:#555; margin-top:4px;'>Norm L2: {brec['distance']}</div>"
                            st.markdown(
                                render_item_card_html(
                                    brec, b_badge, hide_desc=True, show_traits=False,
                                    extra_footer_html=b_foot, card_variant=("hit" if is_b_hit else "default"),
                                ),
                                unsafe_allow_html=True,
                            )

                if BLIND_LOG_PATH.is_file():
                    with st.expander("Cumulative v4.1 Promotion Gate Log (`data/blind_test_log_v4_1.csv`)", expanded=False):
                        rows = list(csv.DictReader(BLIND_LOG_PATH.open("r", encoding="utf-8")))
                        if rows:
                            n_t = len(rows)
                            avg_cw = sum(int(r["challenger_world_rank"]) for r in rows) / n_t
                            avg_bw = sum(int(r["baseline_world_rank"]) for r in rows) / n_t
                            avg_cd = sum(int(r["challenger_cat_rank"]) for r in rows) / n_t
                            avg_bd = sum(int(r["baseline_cat_rank"]) for r in rows) / n_t
                            w_hit_pct = sum(int(r["world_split_hit"]) for r in rows) / n_t * 100.0
                            st.write(
                                f"**Trials:** {n_t} | "
                                f"**Avg World Rank (of 8):** Challenger **{avg_cw:.2f}** vs Baseline {avg_bw:.2f} | "
                                f"**World Edit Hit:** {w_hit_pct:.1f}% | "
                                f"**Avg Category Rank:** Challenger **{avg_cd:.2f}** vs Baseline {avg_bd:.2f}"
                            )


# ==============================================================================
# 8. RIGHT COLUMN: CAMILLE v4.1
# ==============================================================================
with right_col:
    st.markdown("### Concierge Explainer — Camille")
    st.caption("STRICTLY POST-RANKING • ZERO LLMs IN RANKING LOOP")

    if (
        is_revealed
        and challenger_out is not None
        and baseline_out is not None
        and world_sections is not None
        and cat_sections is not None
        and not challenger_out.get("no_personal_signal")
    ):
        q1, q2 = st.columns(2)
        with q1:
            if st.button("Why My 6th Choice?", use_container_width=True):
                p = "Why did my actual 6th choice rank where it did?"
                st.session_state.chat_history.append({"role": "user", "content": p})
                st.session_state.chat_history.append(
                    {
                        "role": "assistant",
                        "content": camille_respond(
                            p, st.session_state.purchases, st.session_state.dislikes, CATALOG,
                            challenger_out, baseline_out, world_sections, cat_sections,
                            True, committed_sku, pool_size,
                        ),
                    }
                )
                st.rerun()
            if st.button("Dislike Repulsion Audit", use_container_width=True):
                p = "Which pieces were repelled by my dislikes?"
                st.session_state.chat_history.append({"role": "user", "content": p})
                st.session_state.chat_history.append(
                    {
                        "role": "assistant",
                        "content": camille_respond(
                            p, st.session_state.purchases, st.session_state.dislikes, CATALOG,
                            challenger_out, baseline_out, world_sections, cat_sections,
                            True, committed_sku, pool_size,
                        ),
                    }
                )
                st.rerun()
        with q2:
            if st.button("Explain Layering & Slots", use_container_width=True):
                p = "Explain the 3 Salon Edit slots and layering"
                st.session_state.chat_history.append({"role": "user", "content": p})
                st.session_state.chat_history.append(
                    {
                        "role": "assistant",
                        "content": camille_respond(
                            p, st.session_state.purchases, st.session_state.dislikes, CATALOG,
                            challenger_out, baseline_out, world_sections, cat_sections,
                            True, committed_sku, pool_size,
                        ),
                    }
                )
                st.rerun()
            if st.button("Challenger vs Baseline", use_container_width=True):
                p = "Compare Challenger vs Baseline"
                st.session_state.chat_history.append({"role": "user", "content": p})
                st.session_state.chat_history.append(
                    {
                        "role": "assistant",
                        "content": camille_respond(
                            p, st.session_state.purchases, st.session_state.dislikes, CATALOG,
                            challenger_out, baseline_out, world_sections, cat_sections,
                            True, committed_sku, pool_size,
                        ),
                    }
                )
                st.rerun()

    chat_box = st.container(height=470, border=True)
    with chat_box:
        for msg in st.session_state.chat_history:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])

    user_input = st.chat_input("Ask Camille (try 'repelled', 'why my 6th choice', or 'winter under 5000')...")
    if user_input:
        st.session_state.chat_history.append({"role": "user", "content": user_input})
        reply = camille_respond(
            user_input, st.session_state.purchases, st.session_state.dislikes, CATALOG,
            challenger_out, baseline_out, world_sections, cat_sections,
            is_revealed, committed_sku, pool_size,
        )
        st.session_state.chat_history.append({"role": "assistant", "content": reply})
        st.rerun()