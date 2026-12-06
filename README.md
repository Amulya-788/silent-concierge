# Silent Concierge — Zero-PII Luxury Edge Recommendation Engine

A sub-50 ms, zero-PII boutique clienteling microservice built for luxury flagship retail (Maison Valois — 30 Avenue Montaigne prototype). Combines **Per-Domain Whitened FashionCLIP (512-D)** visual embeddings with **6D Weighted Gower Style DNA** in pure NumPy over an async **FastAPI + PostgreSQL 16** edge stack — with **zero LLMs in the live ranking loop**.

---

## Architecture Overview

```text
[Reception Apple VAS NFC / 24h Signed Token]
                     │  (Opaque HMAC client_token — Zero Raw PII)
                     ▼
[FastAPI Async Edge Service (appy.py)]
  ├── RAM-Resident 64-SKU Catalog + Per-Domain Whitened FashionCLIP (512-D)
  ├── Pure-NumPy Hybrid Ranker (engine.py) — Zero Pandas on Hot Path
  └── API-Enforced Client-Safe Lookbook Serializer (Strips scores, bins, RFID)
                     │
                     ▼  (asyncpg connection pool)
[Docker PostgreSQL 16 Edge DB — 1 CPU / 512 MB Cap]
  ├── catalog_items        (Immutable attributes + 6D Style DNA vectors)
  ├── boutique_inventory   (Partial B-tree index WHERE stock_qty > 0 + RFID age)
  ├── stock_reservations   (Atomic 5-min soft-lock via SELECT ... FOR UPDATE)
  ├── client_events        (Append-only, week-coarsened dates, zero raw PII)
  └── erasure_tombstones   (GDPR Art. 17 hard delete -> HTTP 410 Gone)
```

---

## Verified Production Benchmarks

### 1. Live FastAPI + PostgreSQL 16 Edge Verification (`test_edge_api.py`)
All 5 production gates passed against containerized PostgreSQL (`1.0 CPU`, `512 MB` RAM limit):

| Production Gate | Verified Result | Status |
| :--- | :--- | :---: |
| **Health & Preloaded Vision RAM** | `storage_mode=postgres`, `64/64` SKUs, `64/64` whitened CLIP vectors | **PASS** |
| **Client-Safe Lookbook Stripping** | `0` leaked internal fields (`scores`, `bin_location`, `stock_qty`, `rfid`) | **PASS** |
| **Concurrent `/reserve` Locking** | `18` simultaneous pulls on `MV-WIN-507` (`avail=3`) → `3` `200 OK`, `15` `409 Conflict` | **PASS** |
| **Typed Floor Outcomes & GDPR Art. 17** | `PASSED_STYLE` suppressed globally; `PASSED_FIT` size-scoped (`FR 36` only); erased token → `HTTP 410` | **PASS** |
| **End-to-End HTTP Latency (`<50 ms` SLA)** | `p50 = 25.19 ms` \| `p95 = 38.77 ms` \| `p99 = 47.03 ms` | **PASS** |

### 2. Core Pure-NumPy Engine Benchmark (`stress_test_math.py`)
* **Within-Section NDCG@3 (500 Multi-Persona Clients):** `0.2453` vs. `.mode() + Weighted L2` Baseline `0.2033` (**`+20.7%` lift**)
* **Pure-NumPy Scoring Latency:** `p50 = 1.493 ms` | `p95 = 2.621 ms` | `p99 = 3.602 ms`
* **Cross-Season Cold-Start Transfer:** Winter-only quiet-luxury clients cleanly receive `Logo = 1` Evening & Gala recommendations with `0` brand faux-pas

---

## Key ML & Systems Design Decisions

1. **Per-Domain Mean-Centered (Whitened) FashionCLIP:** Centers garment and handbag embeddings separately to collapse CLIP's studio-background anisotropy cone (mean pairwise cosine `0.454` → `-0.016`) without pushing isolated handbag packshots into the negative hemisphere against on-model garments.
2. **Cross-Domain Geometry Alignment (Gown-to-Micro-Clutch Fix):** Drops `Scale / Proportion` and atelier `Origin` mismatch penalties on Garment ↔ Handbag pairs (`15%` visual / `85%` shared luxury traits) so a floor-length evening gown (`Scale=5`) and its companion micro clutch (`Scale=1`) incur `0.0000` artificial penalty.
3. **Exact-SKU Suppression Over Blind Neighbor Repulsion (`repulsion_gamma = 0.0`):** In high-ticket luxury retail, untyped rejections are ambiguous (fit, mood, or already owning a similar piece from another maison). Blind embedding repulsion risks costly false negatives; instead, the engine uses exact-SKU suppression, size-aware `PASSED_FIT` advisories, and hard brand guardrails (`is_strict_quiet`).
4. **Pure Taste vs. Outfit Layering Separation:** Per-section rankings (`#1 → #N`) use pure aesthetic fit without hand-coded co-purchase bias; cross-category outfit complements (e.g., silk shirt layered inside a wool overcoat) are isolated cleanly inside Slot 2 of the 3-Card Salon Edit.
5. **Privacy-by-Architecture:** Zero raw customer names, emails, or exact timestamps exist in PostgreSQL or API responses — all events use opaque HMAC tokens and ISO week-coarsened dates, with immediate GDPR Art. 17 tombstones.

---

## Project Structure

| File | Role |
| :--- | :--- |
| `appy.py` | Production FastAPI + `asyncpg` PostgreSQL edge server (`/health`, `/walkin`, `/recommend/global`, `/recommend/section`, `/reserve`, `/outcome`, `/erasure`) |
| `engine.py` | Pure-NumPy hybrid matching engine (Whitened FashionCLIP + 6D Gower + LogSumExp soft-min + Outfit Layering) |
| `catalog_data.py` | 64-SKU luxury flagship catalog across 4 Seasonal Worlds and 5 Departments |
| `docker-compose.yml` | Hardened PostgreSQL 16 Alpine container (`1.0 CPU`, `512m` RAM, loopback-only port binding) |
| `test_edge_api.py` | End-to-end live API verification suite (concurrency race test, Lookbook privacy, GDPR erasure, HTTP latency) |
| `stress_test_math.py` | Offline 500-client ablation and mathematical invariant test suite |
| `live_concierge_demo.py` | Interactive Streamlit double-blind validation & visual audit workbench (with post-ranking deterministic explainer *Camille*) |

---

## Quickstart

### 1. Install Dependencies
```bash
python -m pip install -r requirements.txt
```

### 2. Configure `.env` & Boot PostgreSQL
Create a local `.env` file (never commit secrets):
```env
POSTGRES_USER=concierge_user
POSTGRES_PASSWORD=change_me_strong_password
POSTGRES_DB=silent_concierge
POSTGRES_PORT=5432
```

Start the containerized database:
```bash
docker compose up -d
docker compose ps
```

### 3. Run the FastAPI Edge Server
```bash
python -m uvicorn appy:app --reload --port 8000
```
* **Health Check:** `http://127.0.0.1:8000/health`
* **Interactive Swagger Docs:** `http://127.0.0.1:8000/docs`

### 4. Verify All 5 Production Gates
In a second terminal:
```bash
python test_edge_api.py
```

### 5. Optional: Launch the Double-Blind Visual Workbench
```bash
python -m streamlit run live_concierge_demo.py --theme.base="light"
```