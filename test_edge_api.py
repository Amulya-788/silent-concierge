"""
test_edge_api.py — Production Verification Suite for Silent Concierge v5.2
===========================================================================
Tests live FastAPI + PostgreSQL edge guarantees:
  0. API Key authentication enforcement (missing/bad key -> HTTP 401)
  1. Health & whitened embedding coverage (64/64)
  2. API-enforced Client-Safe Lookbook Mode (zero internal leakage)
  3. Concurrent /reserve race-condition proof (size-scoped SELECT ... FOR UPDATE)
  4. Same-week PURCHASE -> RETURN netting, atomic SOLD decrement + lock release,
     typed outcomes (PASSED_STYLE vs size-aware PASSED_FIT), and full GDPR Art. 17
     erasure enforcement (HTTP 410 across /walkin, /reserve, and /outcome)
  5. End-to-end HTTP latency under live Postgres (p99 < 50 ms)

Run while Docker Compose (or uvicorn appy:app) is listening on port 8000:
  python test_edge_api.py
"""

from __future__ import annotations

import asyncio
import os
import secrets
import time
from pathlib import Path
from typing import List

import httpx
import numpy as np

BASE_URL = os.environ.get("EDGE_BASE_URL", "http://127.0.0.1:8000")
FORBIDDEN_LOOKBOOK_KEYS = {
    "rank_score_pct",
    "aesthetic_fit_pct",
    "visual_sim_pct",
    "bin_location",
    "available_qty",
    "stock_qty",
    "rfid_last_seen_mins",
    "fit_advisory",
}


def _resolve_api_key() -> str:
    env_path = Path(__file__).resolve().parent / ".env"
    if env_path.is_file():
        for raw_line in env_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            line = raw_line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))
    return os.environ.get("EDGE_API_KEY", "dev-boutique-key-change-me").strip() or "dev-boutique-key-change-me"


async def run_all_gates(
    transport: httpx.AsyncBaseTransport | None = None,
    require_postgres: bool = True,
) -> None:
    api_key = _resolve_api_key()
    auth_headers = {"X-Boutique-API-Key": api_key}

    async with httpx.AsyncClient(
        base_url=BASE_URL,
        headers=auth_headers,
        transport=transport,
        timeout=10.0,
    ) as client:
        # ------------------------------------------------------------------
        # GATE 0: AUTHENTICATION ENFORCEMENT
        # ------------------------------------------------------------------
        print("\n=== GATE 0: X-Boutique-API-Key AUTHENTICATION ===")
        r_unauth = await client.post(
            "/walkin",
            json={"client_token": "tok_quiet_paris"},
            headers={"X-Boutique-API-Key": "wrong-key"},
        )
        assert r_unauth.status_code == 401, f"Expected 401 for bad key, got {r_unauth.status_code}"
        print(f"Bad API key rejected with HTTP {r_unauth.status_code}")
        print("RESULT: PASS")

        # ------------------------------------------------------------------
        # GATE 1: HEALTH & POSTGRES STORAGE VERIFICATION
        # ------------------------------------------------------------------
        print("\n=== GATE 1: HEALTH & STORAGE VERIFICATION ===")
        r = await client.get("/health")
        assert r.status_code == 200, f"Health failed: {r.text}"
        h = r.json()
        print(
            f"storage_mode={h['storage_mode']} | skus={h['catalog_skus']} | "
            f"clip={h['fashionclip_whitened_skus']} | auth={h['auth_enforced']}"
        )
        if require_postgres:
            assert h["storage_mode"] == "postgres", f"Expected postgres, got {h['storage_mode']}"
        assert h["catalog_skus"] == 64 and h["fashionclip_whitened_skus"] == 64
        assert h["default_repulsion_gamma"] == 0.0 and h["auth_enforced"] is True
        print("RESULT: PASS")

        # ------------------------------------------------------------------
        # GATE 2: API-ENFORCED CLIENT-SAFE LOOKBOOK STRIPPING
        # ------------------------------------------------------------------
        print("\n=== GATE 2: CLIENT-SAFE LOOKBOOK STRIPPING ===")
        r_safe = await client.post(
            "/recommend/global",
            json={
                "client_token": "tok_quiet_paris",
                "requested_size": "FR 36",
                "top_k": 3,
                "client_safe_lookbook": True,
            },
        )
        assert r_safe.status_code == 200, r_safe.text
        safe_data = r_safe.json()
        leaked = set()
        for card in safe_data["salon_edit_3"] + safe_data["top_k"]:
            leaked |= set(card.keys()) & FORBIDDEN_LOOKBOOK_KEYS
        print(f"Leaked internal fields in Lookbook JSON: {sorted(leaked)}")
        assert not leaked, f"Lookbook leaked fields: {leaked}"
        print("RESULT: PASS")

        # ------------------------------------------------------------------
        # GATE 3: CONCURRENT SIZE-SCOPED /reserve RACE-CONDITION PROOF
        # ------------------------------------------------------------------
        print("\n=== GATE 3: CONCURRENT SIZE-SCOPED /reserve ATOMIC LOCKING ===")
        r_glob = await client.post(
            "/recommend/global",
            json={
                "client_token": "tok_quiet_paris",
                "requested_size": "FR 36",
                "top_k": 20,
                "client_safe_lookbook": False,
            },
        )
        assert r_glob.status_code == 200, r_glob.text
        avail_card = next((c for c in r_glob.json()["top_k"] if c["available_qty"] >= 1), None)
        assert avail_card is not None, "No available SKU left to test /reserve"
        target_sku = avail_card["sku_id"]
        target_sz = avail_card["checked_size"]
        avail_qty = int(avail_card["available_qty"])
        n_conflicts_expected = 15
        total_reqs = avail_qty + n_conflicts_expected

        async def fire_reserve(i: int) -> int:
            resp = await client.post(
                "/reserve",
                json={
                    "client_token": "tok_quiet_paris",
                    "sku_id": target_sku,
                    "size_code": target_sz,
                    "sa_terminal_id": f"IPAD_SALON_{i:02d}",
                },
            )
            return resp.status_code

        statuses = await asyncio.gather(*(fire_reserve(i) for i in range(total_reqs)))
        ok_cnt = statuses.count(200)
        conflict_cnt = statuses.count(409)
        print(
            f"SKU={target_sku} ({target_sz}, initial avail={avail_qty}) | Fired={total_reqs} -> "
            f"200 OK={ok_cnt}, 409 Conflict={conflict_cnt}"
        )
        assert ok_cnt == avail_qty and conflict_cnt == n_conflicts_expected
        print("RESULT: PASS")

        # ------------------------------------------------------------------
        # GATE 4: SAME-WEEK RETURN, ATOMIC SOLD, TYPED OUTCOMES & FULL GDPR 410
        # ------------------------------------------------------------------
        print("\n=== GATE 4: SAME-WEEK RETURN, ATOMIC SOLD, OUTCOMES & GDPR ART. 17 ===")
        tok = f"tok_test_{secrets.token_hex(6)}"
        for sku in ("MV-WIN-501", "MV-CTY-601", "MV-EVE-702"):
            res = await client.post(
                "/outcome",
                json={"client_token": tok, "sku_id": sku, "event_type": "PURCHASE", "size_code": "FR 36"},
            )
            assert res.status_code == 200

        # Same-week PURCHASE -> RETURN must deterministically net to 0 owned
        await client.post(
            "/outcome",
            json={"client_token": tok, "sku_id": "MV-OUT-302", "event_type": "PURCHASE", "size_code": "FR 36"},
        )
        await client.post(
            "/outcome",
            json={"client_token": tok, "sku_id": "MV-OUT-302", "event_type": "RETURN", "size_code": "FR 36"},
        )
        w_res = await client.post("/walkin", json={"client_token": tok})
        assert w_res.status_code == 200
        assert w_res.json()["active_wardrobe_count"] == 3, "Same-week RETURN failed to net out PURCHASE"

        # Dynamically pick an available FR 38 garment so repeated test runs stay green
        r_avail_38 = await client.post(
            "/recommend/global",
            json={"client_token": tok, "requested_size": "FR 38", "top_k": 20},
        )
        assert r_avail_38.status_code == 200, r_avail_38.text
        sold_card = next(
            (c for c in r_avail_38.json()["top_k"] if c["available_qty"] >= 1 and c["checked_size"] == "FR 38"),
            None,
        )
        assert sold_card is not None, "No available FR 38 garment left to test atomic SOLD"
        sold_sku = sold_card["sku_id"]

        r_res_sold = await client.post(
            "/reserve",
            json={"client_token": tok, "sku_id": sold_sku, "size_code": "FR 38"},
        )
        assert r_res_sold.status_code == 200, r_res_sold.text
        r_sold = await client.post(
            "/outcome",
            json={"client_token": tok, "sku_id": sold_sku, "event_type": "SOLD", "size_code": "FR 38"},
        )
        assert r_sold.status_code == 200
        assert r_sold.json()["stock_decremented"] is True
        assert r_sold.json()["reservation_released"] is True

        # Pass one SKU on STYLE and one SKU on FIT (FR 36)
        await client.post(
            "/outcome",
            json={"client_token": tok, "sku_id": "MV-EVE-701", "event_type": "PASSED_STYLE", "size_code": "FR 36"},
        )
        await client.post(
            "/outcome",
            json={"client_token": tok, "sku_id": "MV-EVE-703", "event_type": "PASSED_FIT", "size_code": "FR 36"},
        )

        r_fr36 = await client.post(
            "/recommend/section",
            json={
                "client_token": tok,
                "section_field": "world",
                "section_value": "Evening & Gala",
                "requested_size": "FR 36",
                "top_k": 16,
            },
        )
        items_36 = {x["sku_id"]: x for x in r_fr36.json()["sections"]["Evening & Gala"]["ranked_items"]}
        assert items_36["MV-EVE-701"]["suppressed_exact_pass"] is True
        assert items_36["MV-EVE-703"]["suppressed_exact_pass"] is True

        r_fr38 = await client.post(
            "/recommend/section",
            json={
                "client_token": tok,
                "section_field": "world",
                "section_value": "Evening & Gala",
                "requested_size": "FR 38",
                "top_k": 16,
            },
        )
        items_38 = {x["sku_id"]: x for x in r_fr38.json()["sections"]["Evening & Gala"]["ranked_items"]}
        assert items_38["MV-EVE-701"]["suppressed_exact_pass"] is True
        assert items_38["MV-EVE-703"]["suppressed_exact_pass"] is False
        assert items_38["MV-EVE-703"]["fit_advisory"] is not None

        # GDPR Art. 17 erasure must block /walkin, /reserve, AND /outcome with HTTP 410
        r_erase = await client.post("/erasure", json={"client_token": tok})
        assert r_erase.status_code == 200 and r_erase.json()["erased"] is True
        for ep, payload in [
            ("/walkin", {"client_token": tok}),
            ("/reserve", {"client_token": tok, "sku_id": "MV-EVE-702", "size_code": "FR 36"}),
            ("/outcome", {"client_token": tok, "sku_id": "MV-EVE-702", "event_type": "PURCHASE", "size_code": "FR 36"}),
        ]:
            r_post = await client.post(ep, json=payload)
            assert r_post.status_code == 410, f"Post-erasure {ep} returned {r_post.status_code}, expected 410"
        print("Same-week RETURN, atomic SOLD, typed outcomes, and full GDPR 410 verified.")
        print("RESULT: PASS")

        # ------------------------------------------------------------------
        # GATE 5: END-TO-END HTTP LATENCY (40 CALLS)
        # ------------------------------------------------------------------
        print("\n=== GATE 5: END-TO-END HTTP LATENCY (<50 ms SLA) ===")
        latencies_ms: List[float] = []
        for _ in range(40):
            t0 = time.perf_counter_ns()
            resp = await client.post(
                "/recommend/section",
                json={
                    "client_token": "tok_bimodal_vip",
                    "section_field": "world",
                    "section_value": "Evening & Gala",
                    "requested_size": "FR 36",
                    "top_k": 10,
                },
            )
            assert resp.status_code == 200, resp.text
            latencies_ms.append((time.perf_counter_ns() - t0) / 1e6)

        p50 = float(np.percentile(latencies_ms, 50))
        p95 = float(np.percentile(latencies_ms, 95))
        p99 = float(np.percentile(latencies_ms, 99))
        print(f"End-to-End HTTP Latency | p50={p50:.2f} ms | p95={p95:.2f} ms | p99={p99:.2f} ms")
        assert p99 < 50.0, f"Latency SLA missed: p99={p99:.2f} ms"
        print("RESULT: PASS")

    print("\n" + "=" * 68)
    print("ALL 6 PRODUCTION EDGE GATES PASSED")
    print("=" * 68)


if __name__ == "__main__":
    asyncio.run(run_all_gates())