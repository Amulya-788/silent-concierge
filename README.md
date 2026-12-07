# Silent Concierge — Zero-PII Luxury Edge Recommendation Engine

A sub-50 ms, zero-PII boutique clienteling microservice built for luxury flagship retail (Maison Valois — 30 Avenue Montaigne prototype). Combines **Per-Domain Whitened FashionCLIP (512-D)** visual embeddings with **6D Weighted Gower Style DNA** in pure NumPy over an async **FastAPI + PostgreSQL 16** edge stack — with **zero LLMs in the live ranking loop**.

---

## Architecture Overview

```text
[Reception Apple VAS NFC / 24h Signed Token]
                     │  (Opaque client_token + X-Boutique-API-Key — Zero Raw PII)
                     ▼
[FastAPI Async Edge Service (appy.py v5.2)]
  ├── RAM-Resident 64-SKU Catalog + Per-Domain Whitened FashionCLIP (512-D)
  ├── Pure-NumPy Hybrid Ranker (engine.py) — Zero Pandas on Hot Path
  ├── Constant-Time X-Boutique-API-Key Auth + GDPR Art. 17 Enforcement (All Endpoints)
  └── API-Enforced Client-Safe Lookbook Serializer (Strips scores, bins, RFID)
                     │
                     ▼  (asyncpg connection pool)
[Docker PostgreSQL 16 Edge DB — 1 CPU / 512 MB Cap]
  ├── catalog_items        (Immutable attributes + 6D Style DNA vectors)
  ├── boutique_inventory   (Size-level PK (boutique_id, sku_id, size_code) + RFID age)
  ├── stock_reservations   (Atomic 5-min size-scoped soft-lock via SELECT ... FOR UPDATE)
  ├── client_events        (Append-only, week-coarsened dates + monotonic seq BIGSERIAL)
  └── erasure_tombstones   (GDPR Art. 17 hard delete -> HTTP 410 Gone across all endpoints)
```

---

## Verified Benchmarks

### 1. Edge API Verification Gates (`test_edge_api.py`)
All 6 production gates verified (run against containerized PostgreSQL `1.0 CPU` / `512 MB` RAM limit):

| Production Gate | Verified Behavior | Status |
| :--- | :--- | :---: |
| **API Key Auth (`X-Boutique-API-Key`)** | Missing or invalid key rejected with `HTTP 401` | **PASS** |
| **Health & Preloaded Vision RAM** | `64/64` SKUs, `64/64` whitened CLIP vectors, `auth_enforced=true` | **PASS** |
| **Client-Safe Lookbook Stripping** | `0` leaked internal fields (`scores`, `bin_location`, `stock_qty`, `rfid`) | **PASS** |
| **Size-Scoped Concurrent `/reserve`** | `18` simultaneous pulls on `avail=3` → `3` `200 OK`, `15` `409 Conflict` | **PASS** |
| **Same-Week `RETURN`, Atomic `SOLD` & GDPR Art. 17** | Deterministic `seq` return netting; `SOLD` decrements stock & releases lock; erased token → `HTTP 410` on `/walkin`, `/reserve`, and `/outcome` | **PASS** |
| **End-to-End HTTP Latency (`<50 ms` SLA)** | `p50 = 10.80 ms` \| `p95 = 13.23 ms` \| `p99 = 13.78 ms` across 40 consecutive requests | **PASS** |

### 2. Core Pure-NumPy Engine Benchmark (`stress_test_math.py`)

* **Within-Section NDCG@3 (500 Multi-Persona Clients, Production `repulsion_gamma=0.0`):** `0.2298` vs. `.mode() + Weighted L2` Baseline `0.2033` (**`+13.0%` lift**; research `gamma=0.85`: `0.2303`)
* **Disliked-Style Intrusion:** `16.8%` vs. Baseline `18.2%`
* **Pure-NumPy Scoring Latency:** `p50 = 1.368 ms` | `p95 = 2.571 ms` | `p99 = 3.338 ms`
* **Cross-Season Cold-Start Transfer:** Winter-only quiet-luxury clients cleanly receive `Logo = 1` Evening & Gala recommendations with `0` brand faux-pas

---

## Key ML & Systems Design Decisions

1. **Per-Domain Mean-Centered (Whitened) FashionCLIP:** Centers garment and handbag embeddings separately to collapse CLIP's studio-background anisotropy cone (mean pairwise cosine `0.454` → `-0.016`; Poplin Shirt → Tuxedo vs. Gown separation gap `0.134` → `0.382`).
2. **Cross-Domain Geometry Alignment (Gown-to-Micro-Clutch Fix):** Drops `Scale / Proportion` and atelier `Origin` mismatch penalties on Garment ↔ Handbag pairs (`15%` visual / `85%` shared luxury traits) so a floor-length evening gown (`Scale=5`) and its companion micro clutch (`Scale=1`) incur `0.0000` artificial penalty.
3. **Exact-SKU Suppression Over Blind Neighbor Repulsion (`repulsion_gamma = 0.0`):** Uses exact-SKU suppression, size-aware `PASSED_FIT` advisories, and hard brand guardrails (`is_strict_quiet`) to avoid false-negative neighbor repulsion.
4. **Size-Level Stock & Atomic `SOLD` Reconciliation:** Inventory and 5-minute soft-locks are scoped by `(boutique_id, sku_id, size_code)`. Logging `SOLD` atomically decrements `stock_qty` and clears the client's active reservation in one transaction.
5. **Privacy-by-Architecture:** Zero raw customer names, emails, or exact timestamps exist in PostgreSQL or API responses — all events use opaque tokens, ISO week-coarsened dates paired with a monotonic `seq BIGSERIAL` for deterministic same-week return netting, and immediate GDPR Art. 17 tombstones enforced across all endpoints.

---

## Project Structure

| File | Role |
| :--- | :--- |
| `appy.py` | Production FastAPI + `asyncpg` PostgreSQL edge server (`/health`, `/walkin`, `/recommend/global`, `/recommend/section`, `/reserve`, `/outcome`, `/erasure`) |
| `engine.py` | Pure-NumPy hybrid matching engine (Whitened FashionCLIP + 6D Gower + LogSumExp soft-min + Outfit Layering) |
| `catalog_data.py` | 64-SKU luxury flagship catalog across 4 Seasonal Worlds and 5 Departments |
| `Dockerfile` | Non-root `python:3.12-slim` container for the FastAPI edge service |
| `docker-compose.yml` | Hardened PostgreSQL 16 Alpine + FastAPI API stack (`1.0 CPU`, `512m` RAM, loopback-only bindings) |
| `test_edge_api.py` | End-to-end 6-gate API verification suite (auth, lookbook privacy, concurrency race test, same-week return, atomic `SOLD`, GDPR 410, latency) |
| `stress_test_math.py` | Offline 500-client ablation and mathematical invariant test suite |
| `build_visual_embeddings.py` | Offline FashionCLIP 512-D embedding builder (requires `torch`, `transformers`, `Pillow`) |
| `live_concierge_demo.py` | Interactive Streamlit double-blind validation & visual audit workbench |

---

## Quickstart

### 1. Configure `.env`
Copy `.env.example` to `.env` and set strong secrets (never commit `.env`):
```bash
cp .env.example .env
```

### 2. Boot the Full Containerized Stack (Recommended)
> **Upgrading from v5.1?** Reset the local Postgres volume once (`docker compose down -v`) so the new size-level `boutique_inventory` and `seq` columns initialize cleanly.

```bash
docker compose up -d --build
docker compose ps
```
* **Health Check:** `http://127.0.0.1:8000/health`
* **Interactive Swagger Docs:** `http://127.0.0.1:8000/docs`

### 3. Or Run Locally Without Containerizing the API
```bash
python -m pip install -r requirements.txt
docker compose up -d postgres
python -m uvicorn appy:app --host 127.0.0.1 --port 8000
```

### 4. Verify All 6 Production Gates
```bash
python test_edge_api.py
python stress_test_math.py
```

### 5. Optional: Launch the Double-Blind Visual Workbench
```bash
python -m streamlit run live_concierge_demo.py --theme.base="light"
```