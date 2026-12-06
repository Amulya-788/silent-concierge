"""
test_edge_api.py — Production Verification Suite for Silent Concierge v5.1
===========================================================================
Tests live FastAPI + PostgreSQL edge guarantees:
  1. Health & whitened embedding coverage (64/64)
  2. API-enforced Client-Safe Lookbook Mode (zero internal leakage)
  3. Concurrent /reserve race-condition proof (SELECT ... FOR UPDATE)
  4. Typed floor feedback (PASSED_STYLE vs size-aware PASSED_FIT)
  5. GDPR Art. 17 hard erasure tombstone (HTTP 410 Gone)
  6. End-to-end HTTP latency under live Postgres (p99 < 50 ms)

Run (in a SECOND terminal while uvicorn appy:app is running on port 8000):
  python test_edge_api.py
"""

from __future__ import annotations

import asyncio
import secrets
import time
from typing import List

import httpx
import numpy as np

BASE_URL = "http://127.0.0.1:8000"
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


async def run_all_gates() -> None:
    async with httpx.AsyncClient(base_url=BASE_URL, timeout=10.0) as client:
        # ------------------------------------------------------------------
        # GATE 1: HEALTH & POSTGRES STORAGE VERIFICATION
        # ------------------------------------------------------------------
        print("\n=== GATE 1: HEALTH & POSTGRES VERIFICATION ===")
        r = await client.get("/health")
        assert r.status_code == 200, f"Health failed: {r.text}"
        h = r.json()
        print(
            f"storage_mode={h['storage_mode']} | skus={h['catalog_skus']} | "
            f"clip={h['fashionclip_whitened_skus']} | repulsion_gamma={h['default_repulsion_gamma']}"
        )
        assert h["storage_mode"] == "postgres", f"Expected postgres, got {h['storage_mode']}"
        assert h["catalog_skus"] == 64 and h["fashionclip_whitened_skus"] == 64
        assert h["default_repulsion_gamma"] == 0.0
        print("RESULT: PASS")

        # ------------------------------------------------------------------
        # GATE 2: API-ENFORCED CLIENT-SAFE LOOKBOOK STRIPPING
        # ------------------------------------------------------------------
        print("\n=== GATE 2: CLIENT-SAFE LOOKBOOK STRIPPING ===")
        r_safe = await client.post(
            "/recommend/global",
            json={
                "client_token": "tok_quiet_paris",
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
        # GATE 3: CONCURRENT /reserve RACE-CONDITION PROOF
        # ------------------------------------------------------------------
        print("\n=== GATE 3: CONCURRENT /reserve ATOMIC LOCKING (20 TABLETS) ===")
        r_glob = await client.post(
            "/recommend/global",
            json={"client_token": "tok_quiet_paris", "top_k": 20, "client_safe_lookbook": False},
        )
        assert r_glob.status_code == 200, r_glob.text
        avail_card = next((c for c in r_glob.json()["top_k"] if c["available_qty"] >= 1), None)
        assert avail_card is not None, "No available SKU left to test /reserve (wait 5m or clear stock_reservations)"
        target_sku = avail_card["sku_id"]
        avail_qty = int(avail_card["available_qty"])
        n_conflicts_expected = 15
        total_reqs = avail_qty + n_conflicts_expected

        async def fire_reserve(i: int) -> int:
            resp = await client.post(
                "/reserve",
                json={
                    "client_token": "tok_quiet_paris",
                    "sku_id": target_sku,
                    "sa_terminal_id": f"IPAD_SALON_{i:02d}",
                },
            )
            return resp.status_code

        statuses = await asyncio.gather(*(fire_reserve(i) for i in range(total_reqs)))
        ok_cnt = statuses.count(200)
        conflict_cnt = statuses.count(409)
        print(
            f"SKU={target_sku} (initial avail={avail_qty}) | Fired={total_reqs} concurrent pulls -> "
            f"200 OK={ok_cnt}, 409 Conflict={conflict_cnt}"
        )
        assert ok_cnt == avail_qty and conflict_cnt == n_conflicts_expected
        print("RESULT: PASS")

        # ------------------------------------------------------------------
        # GATE 4: TYPED OUTCOMES (PASSED_STYLE vs SIZE-AWARE PASSED_FIT) + ERASURE
        # ------------------------------------------------------------------
        print("\n=== GATE 4: TYPED OUTCOMES & GDPR ART. 17 ERASURE ===")
        tok = f"tok_test_{secrets.token_hex(6)}"
        for sku in ("MV-WIN-501", "MV-CTY-601", "MV-EVE-702"):
            res = await client.post(
                "/outcome",
                json={"client_token": tok, "sku_id": sku, "event_type": "PURCHASE", "size_code": "FR 36"},
            )
            assert res.status_code == 200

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
        print("PASSED_STYLE suppressed globally; PASSED_FIT suppressed in FR 36 only & advisory shown in FR 38.")

        # GDPR Art. 17 erasure
        r_erase = await client.post("/erasure", json={"client_token": tok})
        assert r_erase.status_code == 200 and r_erase.json()["erased"] is True
        r_after = await client.post("/walkin", json={"client_token": tok})
        print(f"Post-erasure /walkin status: HTTP {r_after.status_code} (target: 410)")
        assert r_after.status_code == 410
        print("RESULT: PASS")

        # ------------------------------------------------------------------
        # GATE 5: END-TO-END HTTP LATENCY UNDER LIVE POSTGRES (40 CALLS)
        # ------------------------------------------------------------------
        print("\n=== GATE 5: LIVE POSTGRES + NUMPY HTTP LATENCY (<50 ms SLA) ===")
        latencies_ms: List[float] = []
        for _ in range(40):
            t0 = time.perf_counter_ns()
            resp = await client.post(
                "/recommend/section",
                json={
                    "client_token": "tok_bimodal_vip",
                    "section_field": "world",
                    "section_value": "Evening & Gala",
                    "top_k": 10,
                },
            )
            assert resp.status_code == 200, resp.text
            latencies_ms.append((time.perf_counter_ns() - t0) / 1e6)

        p50 = float(np.percentile(latencies_ms, 50))
        p95 = float(np.percentile(latencies_ms, 95))
        p99 = float(np.percentile(latencies_ms, 99))
        print(f"End-to-End HTTP Latency (Postgres + Engine) | p50={p50:.2f} ms | p95={p95:.2f} ms | p99={p99:.2f} ms")
        assert p99 < 50.0, f"Latency SLA missed: p99={p99:.2f} ms"
        print("RESULT: PASS")

    print("\n" + "=" * 68)
    print("ALL 5 PRODUCTION EDGE GATES PASSED AGAINST LIVE POSTGRESQL")
    print("=" * 68)


if __name__ == "__main__":
    asyncio.run(run_all_gates())