"""
appy.py — Silent Concierge v5.2 Production FastAPI + PostgreSQL Edge Service
=============================================================================
- Pure-NumPy inference via engine.py (Per-Domain Whitened FashionCLIP + 6D Gower)
- Zero Pandas on the hot path; catalog & whitened embeddings preloaded in RAM at startup
- Auto-reads .env (DATABASE_URL or POSTGRES_USER/PASSWORD/DB/PORT) to connect to Postgres
- Zero raw PII in DB schema, API payloads, or logs (opaque client tokens + week-coarsened dates)
- Exact-SKU suppression (repulsion_gamma=0.0) + typed floor outcomes (SOLD / PASSED_STYLE / PASSED_FIT)
- Size-level boutique inventory + atomic SOLD stock decrement & soft-lock release
- Monotonic seq BIGSERIAL on client_events for deterministic same-week RETURN netting
- Constant-time X-Boutique-API-Key auth on all client-data & mutating endpoints
- GDPR Art. 17 erasure tombstones enforced on every client endpoint (HTTP 410 Gone)

Run locally:
  python -m uvicorn appy:app --host 127.0.0.1 --port 8000
"""

from __future__ import annotations

import asyncio
import datetime
import hmac
import logging
import os
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncIterator, Dict, List, Literal, Optional, Set, Tuple
from urllib.parse import quote_plus

from fastapi import Depends, FastAPI, Header, HTTPException, status
from pydantic import BaseModel, Field

from catalog_data import DEPARTMENTS, SEASONAL_WORLDS, get_base_catalog
from engine import load_visual_embeddings, run_challenger_engine

try:
    import asyncpg  # type: ignore[import-not-found]
except ImportError:
    asyncpg = None  # type: ignore[assignment]

logger = logging.getLogger("silent_concierge")


# ==============================================================================
# 0. AUTOMATIC .env LOADER & POSTGRES CONNECTION RESOLVER
# ==============================================================================
def _load_dotenv_if_present() -> None:
    """Loads key=value pairs from local .env without requiring external packages."""
    env_path = Path(__file__).resolve().parent / ".env"
    if not env_path.is_file():
        return
    for raw_line in env_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def _resolve_database_url() -> str:
    """Builds a PostgreSQL DSN from DATABASE_URL or Docker Compose POSTGRES_* variables."""
    _load_dotenv_if_present()
    explicit = os.environ.get("DATABASE_URL", "").strip()
    if explicit:
        return explicit

    pg_user = os.environ.get("POSTGRES_USER", "").strip()
    pg_pass = os.environ.get("POSTGRES_PASSWORD", "").strip()
    pg_db = os.environ.get("POSTGRES_DB", "").strip()
    pg_port = os.environ.get("POSTGRES_PORT", "5432").strip()
    pg_host = os.environ.get("POSTGRES_HOST", "127.0.0.1").strip()
    if pg_user and pg_pass and pg_db:
        return f"postgresql://{quote_plus(pg_user)}:{quote_plus(pg_pass)}@{pg_host}:{pg_port}/{pg_db}"
    return ""


# ==============================================================================
# 1. ZERO-PII POSTGRESQL SCHEMA (SIZE-LEVEL INVENTORY + MONOTONIC EVENT SEQ)
# ==============================================================================
SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS catalog_items (
    sku_id          TEXT PRIMARY KEY,
    name            TEXT NOT NULL,
    category        TEXT NOT NULL,
    sub_category    TEXT NOT NULL,
    world           TEXT NOT NULL,
    origin          TEXT NOT NULL,
    colorway        TEXT NOT NULL,
    price_eur       INTEGER NOT NULL,
    style_vector    SMALLINT[] NOT NULL,
    taxonomy_ver    TEXT NOT NULL DEFAULT 'v4.2'
);

CREATE TABLE IF NOT EXISTS boutique_inventory (
    boutique_id         TEXT NOT NULL,
    sku_id              TEXT NOT NULL REFERENCES catalog_items(sku_id),
    size_code           TEXT NOT NULL DEFAULT 'ONE_SIZE',
    bin_location        TEXT NOT NULL,
    stock_qty           INTEGER NOT NULL CHECK (stock_qty >= 0),
    rfid_last_seen_mins INTEGER NOT NULL DEFAULT 5,
    PRIMARY KEY (boutique_id, sku_id, size_code)
);

CREATE INDEX IF NOT EXISTS idx_boutique_instock
    ON boutique_inventory (boutique_id, sku_id, size_code)
    WHERE stock_qty > 0;

CREATE TABLE IF NOT EXISTS stock_reservations (
    reservation_id  UUID PRIMARY KEY,
    boutique_id     TEXT NOT NULL,
    sku_id          TEXT NOT NULL REFERENCES catalog_items(sku_id),
    size_code       TEXT NOT NULL DEFAULT 'ONE_SIZE',
    client_token    TEXT NOT NULL,
    sa_terminal_id  TEXT NOT NULL,
    expires_at      TIMESTAMPTZ NOT NULL,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_active_reservations
    ON stock_reservations (boutique_id, sku_id, size_code, expires_at);

CREATE TABLE IF NOT EXISTS client_events (
    seq             BIGSERIAL NOT NULL,
    event_id        UUID PRIMARY KEY,
    client_token    TEXT NOT NULL,
    boutique_id     TEXT NOT NULL,
    sku_id          TEXT NOT NULL REFERENCES catalog_items(sku_id),
    event_type      TEXT NOT NULL CHECK (
                        event_type IN ('PURCHASE', 'RETURN', 'SOLD', 'PASSED_STYLE', 'PASSED_FIT')
                    ),
    size_code       TEXT NOT NULL DEFAULT 'ONE_SIZE',
    is_gift         BOOLEAN NOT NULL DEFAULT FALSE,
    event_week      DATE NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_client_events_token
    ON client_events (client_token, event_week, seq);

CREATE TABLE IF NOT EXISTS erasure_tombstones (
    client_token    TEXT PRIMARY KEY,
    erased_at       TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
"""

_load_dotenv_if_present()
BOUTIQUE_ID = os.environ.get("BOUTIQUE_ID", "PARIS_AV_MONTAIGNE")
EDGE_ENV = os.environ.get("EDGE_ENV", "development").strip().lower()
_DEV_FALLBACK_KEY = "dev-boutique-key-change-me"
EDGE_API_KEY = os.environ.get("EDGE_API_KEY", "").strip()
RESERVATION_TTL_SECONDS = 300  # 5-minute atomic runner soft-lock
GARMENT_SIZES: Tuple[str, ...] = ("FR 34", "FR 36", "FR 38", "FR 40")
DEFAULT_GARMENT_SIZE = "FR 36"


def _active_api_key() -> str:
    if EDGE_API_KEY:
        return EDGE_API_KEY
    if EDGE_ENV == "production":
        raise RuntimeError("EDGE_API_KEY must be set when EDGE_ENV=production.")
    return _DEV_FALLBACK_KEY


async def verify_api_key(
    x_boutique_api_key: Optional[str] = Header(default=None, alias="X-Boutique-API-Key"),
) -> None:
    expected = _active_api_key()
    if not x_boutique_api_key or not hmac.compare_digest(x_boutique_api_key, expected):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing or invalid X-Boutique-API-Key header.",
        )


def week_coarsened_utc_date() -> datetime.date:
    """Coarsens timestamps to Monday of the current ISO week for zero-PII temporal privacy."""
    today = datetime.datetime.now(datetime.timezone.utc).date()
    return today - datetime.timedelta(days=today.weekday())


def _normalize_size_code(item: Dict[str, Any], size_code: Optional[str]) -> str:
    if item["category"] == "Handbags":
        return "ONE_SIZE"
    if not size_code or size_code.strip().upper() == "ONE_SIZE":
        return DEFAULT_GARMENT_SIZE
    return size_code.strip().upper()


def _sql_garment_size(req_sz_norm: str) -> str:
    """Maps ONE_SIZE requests to DEFAULT_GARMENT_SIZE so Postgres matches RAM fallback parity."""
    return DEFAULT_GARMENT_SIZE if req_sz_norm == "ONE_SIZE" else req_sz_norm


# ==============================================================================
# 2. REQUEST & RESPONSE SCHEMAS (STRICT PYDANTIC CONTRACTS)
# ==============================================================================
class WalkinRequest(BaseModel):
    client_token: str = Field(..., min_length=4, max_length=64, examples=["tok_quiet_paris"])
    trigger_mode: Literal["APPLE_VAS_NFC", "APPOINTMENT_24H_TOKEN"] = "APPLE_VAS_NFC"
    salon_zone: str = Field(default="Salon 2", max_length=32)


class GlobalRecommendRequest(BaseModel):
    client_token: str = Field(..., min_length=4, max_length=64, examples=["tok_quiet_paris"])
    target_worlds: List[str] = Field(default_factory=list)
    requested_size: Optional[str] = Field(default=None, examples=["FR 36"])
    top_k: int = Field(default=3, ge=1, le=20)
    enable_recency_decay: bool = False
    client_safe_lookbook: bool = False


class SectionRecommendRequest(BaseModel):
    client_token: str = Field(..., min_length=4, max_length=64, examples=["tok_quiet_paris"])
    section_field: Literal["world", "category"] = "world"
    section_value: Optional[str] = Field(
        default=None,
        description="Leave null to rank ALL sections independently; or specify e.g. 'Winter & Knitwear' or 'Handbags'.",
    )
    requested_size: Optional[str] = Field(default=None, examples=["FR 36"])
    top_k: int = Field(default=10, ge=1, le=64)
    enable_recency_decay: bool = False
    client_safe_lookbook: bool = False


class ReserveRequest(BaseModel):
    client_token: str = Field(..., min_length=4, max_length=64, examples=["tok_quiet_paris"])
    sku_id: str = Field(..., examples=["MV-EVE-702"])
    size_code: Optional[str] = Field(default=None, max_length=16, examples=["FR 36"])
    sa_terminal_id: str = Field(default="IPAD_SALON_02", max_length=32)


class OutcomeRequest(BaseModel):
    client_token: str = Field(..., min_length=4, max_length=64, examples=["tok_quiet_paris"])
    sku_id: str = Field(..., examples=["MV-EVE-702"])
    event_type: Literal["PURCHASE", "RETURN", "SOLD", "PASSED_STYLE", "PASSED_FIT"]
    size_code: str = Field(default="ONE_SIZE", max_length=16)
    is_gift: bool = False


class ErasureRequest(BaseModel):
    client_token: str = Field(..., min_length=4, max_length=64)


# ==============================================================================
# 3. DUAL-MODE EDGE STORE (POSTGRESQL ASYNCPG + THREAD-SAFE RAM FALLBACK)
# ==============================================================================
class EdgeStore:
    def __init__(self) -> None:
        self.catalog: List[Dict[str, Any]] = []
        self.catalog_by_sku: Dict[str, Dict[str, Any]] = {}
        self.whitened_emb_count: int = 0
        self.pool: Any = None
        self.storage_mode: Literal["postgres", "memory_fallback"] = "memory_fallback"
        self.db_status_note: str = "Not initialized"

        # Local fallback state (guarded by asyncio.Lock for atomic reservation parity)
        self._lock = asyncio.Lock()
        self._seq_counter: int = 0
        self._events: List[Dict[str, Any]] = []
        self._reservations: List[Dict[str, Any]] = []
        self._erased_tokens: Set[str] = set()
        # Keyed by (sku_id, size_code)
        self._inventory: Dict[Tuple[str, str], Dict[str, Any]] = {}

    @staticmethod
    def _demo_seed_histories() -> Dict[str, List[Tuple[str, str, bool]]]:
        """Three zero-PII opaque demo tokens for immediate Swagger / load testing."""
        return {
            "tok_quiet_paris": [
                ("MV-OUT-101", "FR 36", False),
                ("MV-TOP-104", "FR 36", False),
                ("MV-BTM-107", "FR 36", False),
                ("MV-BAG-109", "ONE_SIZE", False),
            ],
            "tok_gala_milan": [
                ("MV-OUT-202", "FR 38", False),
                ("MV-DRS-205", "FR 38", False),
                ("MV-BAG-209", "ONE_SIZE", False),
                ("MV-BTM-208", "FR 38", False),
            ],
            "tok_bimodal_vip": [
                ("MV-WIN-501", "FR 36", False),
                ("MV-CTY-601", "FR 36", False),
                ("MV-EVE-702", "FR 36", False),
                ("MV-TOP-404", "FR 36", False),
                ("MV-OUT-302", "FR 42", True),  # Gift — quarantined by engine.py
            ],
        }

    @staticmethod
    def _seed_sizes_for_item(item: Dict[str, Any]) -> Tuple[str, ...]:
        return ("ONE_SIZE",) if item["category"] == "Handbags" else GARMENT_SIZES

    async def startup(self) -> None:
        # Fail fast if production mode is missing an API key
        _active_api_key()

        # 1. Preload 64-SKU catalog & per-domain whitened FashionCLIP embeddings into RAM once
        self.catalog = get_base_catalog()
        self.catalog_by_sku = {c["sku_id"]: c for c in self.catalog}
        emb_map = load_visual_embeddings(whitened=True)
        self.whitened_emb_count = sum(1 for s in self.catalog_by_sku if s in emb_map)

        self._inventory.clear()
        for item in self.catalog:
            for sz in self._seed_sizes_for_item(item):
                self._inventory[(item["sku_id"], sz)] = {
                    "bin_location": item["bin_location"],
                    "stock_qty": int(item["stock_qty"]),
                    "rfid_last_seen_mins": int(item["rfid_last_seen_mins"]),
                }

        # 2. Connect to PostgreSQL automatically using .env (DATABASE_URL or POSTGRES_*)
        db_url = _resolve_database_url()
        if db_url and asyncpg is not None:
            try:
                self.pool = await asyncpg.create_pool(
                    dsn=db_url, min_size=2, max_size=10, command_timeout=5.0
                )
                async with self.pool.acquire() as conn:
                    await conn.execute(SCHEMA_SQL)
                    await self._seed_postgres_catalog(conn)
                self.storage_mode = "postgres"
                self.db_status_note = "Connected to PostgreSQL"
                return
            except Exception as exc:
                self.pool = None
                logger.warning("Postgres startup failed (%s: %s); falling back to RAM.", type(exc).__name__, exc)
                self.db_status_note = "Postgres unavailable; using RAM fallback"
        elif db_url and asyncpg is None:
            self.db_status_note = "asyncpg driver not installed; using RAM fallback"
        else:
            self.db_status_note = "Database config missing; using RAM fallback"

        self._seed_demo_tokens_memory()
        self.storage_mode = "memory_fallback"

    async def shutdown(self) -> None:
        if self.pool is not None:
            await self.pool.close()
            self.pool = None

    async def _seed_postgres_catalog(self, conn: Any) -> None:
        for item in self.catalog:
            await conn.execute(
                """
                INSERT INTO catalog_items (
                    sku_id, name, category, sub_category, world, origin, colorway, price_eur, style_vector
                ) VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9)
                ON CONFLICT (sku_id) DO NOTHING
                """,
                item["sku_id"],
                item["name"],
                item["category"],
                item["sub_category"],
                item["world"],
                item["origin"],
                item["colorway"],
                int(item["price"]),
                [int(v) for v in item["vector"]],
            )
            for sz in self._seed_sizes_for_item(item):
                await conn.execute(
                    """
                    INSERT INTO boutique_inventory (
                        boutique_id, sku_id, size_code, bin_location, stock_qty, rfid_last_seen_mins
                    ) VALUES ($1, $2, $3, $4, $5, $6)
                    ON CONFLICT (boutique_id, sku_id, size_code) DO NOTHING
                    """,
                    BOUTIQUE_ID,
                    item["sku_id"],
                    sz,
                    item["bin_location"],
                    int(item["stock_qty"]),
                    int(item["rfid_last_seen_mins"]),
                )

        existing_events = int(await conn.fetchval("SELECT COUNT(*) FROM client_events"))
        if existing_events == 0:
            wk = week_coarsened_utc_date()
            for tok, entries in self._demo_seed_histories().items():
                for sku_id, sz, is_gift in entries:
                    if sku_id in self.catalog_by_sku:
                        await conn.execute(
                            """
                            INSERT INTO client_events (
                                event_id, client_token, boutique_id, sku_id,
                                event_type, size_code, is_gift, event_week
                            ) VALUES ($1, $2, $3, $4, 'PURCHASE', $5, $6, $7)
                            """,
                            uuid.uuid4(),
                            tok,
                            BOUTIQUE_ID,
                            sku_id,
                            sz,
                            is_gift,
                            wk,
                        )

    def _seed_demo_tokens_memory(self) -> None:
        self._events.clear()
        self._seq_counter = 0
        wk = week_coarsened_utc_date()
        for tok, entries in self._demo_seed_histories().items():
            for sku_id, sz, is_gift in entries:
                if sku_id in self.catalog_by_sku:
                    self._seq_counter += 1
                    self._events.append(
                        {
                            "seq": self._seq_counter,
                            "event_id": str(uuid.uuid4()),
                            "client_token": tok,
                            "boutique_id": BOUTIQUE_ID,
                            "sku_id": sku_id,
                            "event_type": "PURCHASE",
                            "size_code": sz,
                            "is_gift": is_gift,
                            "event_week": wk,
                        }
                    )

    async def is_erased(self, client_token: str) -> bool:
        if self.pool is not None:
            async with self.pool.acquire() as conn:
                row = await conn.fetchrow(
                    "SELECT 1 FROM erasure_tombstones WHERE client_token = $1", client_token
                )
                return row is not None
        return client_token in self._erased_tokens

    async def load_client_state(
        self, client_token: str, requested_size: Optional[str] = None
    ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, str]]:
        """
        Reconstructs active personal purchase history (netting out returns in deterministic
        seq order while matching size_code & gift flag) and exact-SKU suppressions:
        - PURCHASE / SOLD -> increments net ownership (gift flag preserved for quarantine)
        - RETURN          -> nets out matching prior purchase (size + gift aware, even same-week)
        - PASSED_STYLE    -> exact-SKU suppression (never re-pitched)
        - PASSED_FIT      -> suppresses ONLY if requested_size matches the failed size_code;
                             otherwise stays eligible with an SA fit advisory note
        """
        if self.pool is not None:
            async with self.pool.acquire() as conn:
                rows = await conn.fetch(
                    """
                    SELECT seq, sku_id, event_type, size_code, is_gift
                    FROM client_events
                    WHERE client_token = $1
                    ORDER BY event_week ASC, seq ASC
                    """,
                    client_token,
                )
                events = [dict(r) for r in rows]
        else:
            events = sorted(
                (e for e in self._events if e["client_token"] == client_token),
                key=lambda e: (e["event_week"], e["seq"]),
            )

        net_owned_stack: Dict[str, List[Dict[str, Any]]] = {}
        suppressed_skus: Set[str] = set()
        fit_notes: Dict[str, str] = {}
        req_sz_norm = requested_size.strip().upper() if requested_size else None

        for ev in events:
            sku = str(ev["sku_id"])
            if sku not in self.catalog_by_sku:
                continue
            etype = str(ev["event_type"])
            sz = str(ev.get("size_code", "ONE_SIZE")).strip().upper()
            is_gift = bool(ev.get("is_gift", False))

            if etype in ("PURCHASE", "SOLD"):
                item_rec = dict(self.catalog_by_sku[sku])
                item_rec["is_gift"] = is_gift
                item_rec["is_returned"] = False
                item_rec["purchased_size"] = sz
                net_owned_stack.setdefault(sku, []).append(item_rec)
            elif etype == "RETURN":
                stack = net_owned_stack.get(sku)
                if stack:
                    # Prefer exact (size, is_gift) match, then size match, then latest entry
                    exact_idx = next(
                        (
                            i
                            for i in range(len(stack) - 1, -1, -1)
                            if stack[i].get("purchased_size") == sz
                            and bool(stack[i].get("is_gift", False)) == is_gift
                        ),
                        None,
                    )
                    if exact_idx is None:
                        exact_idx = next(
                            (
                                i
                                for i in range(len(stack) - 1, -1, -1)
                                if stack[i].get("purchased_size") == sz
                            ),
                            len(stack) - 1,
                        )
                    stack.pop(exact_idx)
            elif etype == "PASSED_STYLE":
                suppressed_skus.add(sku)
            elif etype == "PASSED_FIT":
                if req_sz_norm is not None and sz == req_sz_norm:
                    suppressed_skus.add(sku)
                else:
                    fit_notes[sku] = f"Prior fit pass in {sz}; check alternate size or atelier alteration."

        purchases: List[Dict[str, Any]] = []
        for stack in net_owned_stack.values():
            purchases.extend(stack)

        suppressed_items = [self.catalog_by_sku[s] for s in sorted(suppressed_skus)]
        return purchases, suppressed_items, fit_notes

    async def get_active_reservations_map(
        self, requested_size: Optional[str] = None
    ) -> Dict[str, int]:
        now = datetime.datetime.now(datetime.timezone.utc)
        req_sz_norm = requested_size.strip().upper() if requested_size else None

        if self.pool is not None:
            async with self.pool.acquire() as conn:
                if req_sz_norm is not None:
                    garment_sz = _sql_garment_size(req_sz_norm)
                    rows = await conn.fetch(
                        """
                        SELECT sku_id, COUNT(*)::INT AS qty
                        FROM stock_reservations
                        WHERE boutique_id = $1
                          AND expires_at > NOW()
                          AND size_code IN ($2, 'ONE_SIZE')
                        GROUP BY sku_id
                        """,
                        BOUTIQUE_ID,
                        garment_sz,
                    )
                else:
                    rows = await conn.fetch(
                        """
                        SELECT sku_id, COUNT(*)::INT AS qty
                        FROM stock_reservations
                        WHERE boutique_id = $1 AND expires_at > NOW()
                        GROUP BY sku_id
                        """,
                        BOUTIQUE_ID,
                    )
                return {str(r["sku_id"]): int(r["qty"]) for r in rows}

        async with self._lock:
            self._reservations = [r for r in self._reservations if r["expires_at"] > now]
            counts: Dict[str, int] = {}
            for r in self._reservations:
                sku = str(r["sku_id"])
                if req_sz_norm is not None:
                    expected_sz = _normalize_size_code(self.catalog_by_sku[sku], req_sz_norm)
                    if r["size_code"] != expected_sz:
                        continue
                counts[sku] = counts.get(sku, 0) + 1
            return counts

    async def get_live_catalog_pool(
        self, requested_size: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        req_sz_norm = requested_size.strip().upper() if requested_size else None
        inv_by_sku_sz: Dict[Tuple[str, str], Dict[str, Any]] = {}
        inv_agg: Dict[str, Dict[str, Any]] = {}

        if self.pool is not None:
            async with self.pool.acquire() as conn:
                if req_sz_norm is not None:
                    garment_sz = _sql_garment_size(req_sz_norm)
                    rows = await conn.fetch(
                        """
                        SELECT sku_id, size_code, bin_location, stock_qty, rfid_last_seen_mins
                        FROM boutique_inventory
                        WHERE boutique_id = $1 AND size_code IN ($2, 'ONE_SIZE')
                        """,
                        BOUTIQUE_ID,
                        garment_sz,
                    )
                    inv_by_sku_sz = {(str(r["sku_id"]), str(r["size_code"])): dict(r) for r in rows}
                else:
                    rows = await conn.fetch(
                        """
                        SELECT sku_id,
                               MIN(bin_location) AS bin_location,
                               SUM(stock_qty)::INT AS stock_qty,
                               MIN(rfid_last_seen_mins)::INT AS rfid_last_seen_mins
                        FROM boutique_inventory
                        WHERE boutique_id = $1
                        GROUP BY sku_id
                        """,
                        BOUTIQUE_ID,
                    )
                    inv_agg = {str(r["sku_id"]): dict(r) for r in rows}
        else:
            if req_sz_norm is not None:
                inv_by_sku_sz = self._inventory
            else:
                for (sku, _sz), rec in self._inventory.items():
                    if sku not in inv_agg:
                        inv_agg[sku] = {
                            "bin_location": rec["bin_location"],
                            "stock_qty": int(rec["stock_qty"]),
                            "rfid_last_seen_mins": int(rec["rfid_last_seen_mins"]),
                        }
                    else:
                        inv_agg[sku]["stock_qty"] += int(rec["stock_qty"])
                        inv_agg[sku]["rfid_last_seen_mins"] = min(
                            inv_agg[sku]["rfid_last_seen_mins"], int(rec["rfid_last_seen_mins"])
                        )

        pool: List[Dict[str, Any]] = []
        for base in self.catalog:
            item = dict(base)
            if req_sz_norm is not None:
                target_sz = _normalize_size_code(item, req_sz_norm)
                inv = inv_by_sku_sz.get((item["sku_id"], target_sz))
                item["checked_size"] = target_sz
                if inv is not None:
                    item["bin_location"] = str(inv["bin_location"])
                    item["stock_qty"] = int(inv["stock_qty"])
                    item["rfid_last_seen_mins"] = int(inv["rfid_last_seen_mins"])
                else:
                    item["stock_qty"] = 0
            else:
                inv = inv_agg.get(item["sku_id"])
                item["checked_size"] = "ALL_SIZES" if item["category"] != "Handbags" else "ONE_SIZE"
                if inv is not None:
                    item["bin_location"] = str(inv["bin_location"])
                    item["stock_qty"] = int(inv["stock_qty"])
                    item["rfid_last_seen_mins"] = int(inv["rfid_last_seen_mins"])
            pool.append(item)
        return pool

    async def reserve_sku_atomic(
        self, client_token: str, sku_id: str, size_code: Optional[str], sa_terminal_id: str
    ) -> Dict[str, Any]:
        if await self.is_erased(client_token):
            raise HTTPException(
                status_code=status.HTTP_410_GONE,
                detail="Client token erased under GDPR Art. 17 tombstone.",
            )
        item = self.catalog_by_sku.get(sku_id)
        if item is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Unknown SKU: {sku_id}")

        norm_size = _normalize_size_code(item, size_code)
        res_id = uuid.uuid4()
        now = datetime.datetime.now(datetime.timezone.utc)
        expires_at = now + datetime.timedelta(seconds=RESERVATION_TTL_SECONDS)

        if self.pool is not None:
            async with self.pool.acquire() as conn:
                async with conn.transaction():
                    inv_row = await conn.fetchrow(
                        """
                        SELECT stock_qty, bin_location, rfid_last_seen_mins
                        FROM boutique_inventory
                        WHERE boutique_id = $1 AND sku_id = $2 AND size_code = $3
                        FOR UPDATE
                        """,
                        BOUTIQUE_ID,
                        sku_id,
                        norm_size,
                    )
                    if inv_row is None:
                        raise HTTPException(
                            status_code=404,
                            detail=f"SKU {sku_id} in size {norm_size} is not stocked in this boutique.",
                        )
                    active_cnt = int(
                        await conn.fetchval(
                            """
                            SELECT COUNT(*) FROM stock_reservations
                            WHERE boutique_id = $1 AND sku_id = $2 AND size_code = $3 AND expires_at > NOW()
                            """,
                            BOUTIQUE_ID,
                            sku_id,
                            norm_size,
                        )
                    )
                    stock_qty = int(inv_row["stock_qty"])
                    if active_cnt >= stock_qty:
                        raise HTTPException(
                            status_code=status.HTTP_409_CONFLICT,
                            detail=f"All {stock_qty} unit(s) of {sku_id} ({norm_size}) are currently soft-locked.",
                        )
                    await conn.execute(
                        """
                        INSERT INTO stock_reservations (
                            reservation_id, boutique_id, sku_id, size_code, client_token, sa_terminal_id, expires_at
                        ) VALUES ($1, $2, $3, $4, $5, $6, $7)
                        """,
                        res_id,
                        BOUTIQUE_ID,
                        sku_id,
                        norm_size,
                        client_token,
                        sa_terminal_id,
                        expires_at,
                    )
                    remaining = stock_qty - (active_cnt + 1)
                    bin_loc = str(inv_row["bin_location"])
        else:
            async with self._lock:
                self._reservations = [r for r in self._reservations if r["expires_at"] > now]
                inv = self._inventory.get((sku_id, norm_size))
                if inv is None:
                    raise HTTPException(
                        status_code=404,
                        detail=f"SKU {sku_id} in size {norm_size} is not stocked in this boutique.",
                    )
                stock_qty = int(inv["stock_qty"])
                active_cnt = sum(
                    1
                    for r in self._reservations
                    if r["sku_id"] == sku_id and r["size_code"] == norm_size
                )
                if active_cnt >= stock_qty:
                    raise HTTPException(
                        status_code=status.HTTP_409_CONFLICT,
                        detail=f"All {stock_qty} unit(s) of {sku_id} ({norm_size}) are currently soft-locked.",
                    )
                self._reservations.append(
                    {
                        "reservation_id": str(res_id),
                        "boutique_id": BOUTIQUE_ID,
                        "sku_id": sku_id,
                        "size_code": norm_size,
                        "client_token": client_token,
                        "sa_terminal_id": sa_terminal_id,
                        "expires_at": expires_at,
                        "created_at": now,
                    }
                )
                remaining = stock_qty - (active_cnt + 1)
                bin_loc = str(inv["bin_location"])

        return {
            "reservation_id": str(res_id),
            "sku_id": sku_id,
            "size_code": norm_size,
            "bin_location": bin_loc,
            "remaining_available_qty": remaining,
            "expires_at_utc": expires_at.isoformat(),
            "ttl_seconds": RESERVATION_TTL_SECONDS,
        }

    async def record_event(self, req: OutcomeRequest) -> Dict[str, Any]:
        if await self.is_erased(req.client_token):
            raise HTTPException(
                status_code=status.HTTP_410_GONE,
                detail="Client token erased under GDPR Art. 17 tombstone.",
            )
        item = self.catalog_by_sku.get(req.sku_id)
        if item is None:
            raise HTTPException(status_code=404, detail=f"Unknown SKU: {req.sku_id}")

        norm_size = _normalize_size_code(item, req.size_code)
        ev_id = uuid.uuid4()
        wk = week_coarsened_utc_date()
        stock_decremented = False
        reservation_released = False

        if self.pool is not None:
            async with self.pool.acquire() as conn:
                async with conn.transaction():
                    await conn.execute(
                        """
                        INSERT INTO client_events (
                            event_id, client_token, boutique_id, sku_id, event_type, size_code, is_gift, event_week
                        ) VALUES ($1, $2, $3, $4, $5, $6, $7, $8)
                        """,
                        ev_id,
                        req.client_token,
                        BOUTIQUE_ID,
                        req.sku_id,
                        req.event_type,
                        norm_size,
                        req.is_gift,
                        wk,
                    )
                    if req.event_type == "SOLD":
                        updated = await conn.fetchrow(
                            """
                            UPDATE boutique_inventory
                            SET stock_qty = stock_qty - 1
                            WHERE boutique_id = $1
                              AND sku_id = $2
                              AND size_code = $3
                              AND stock_qty > 0
                            RETURNING stock_qty
                            """,
                            BOUTIQUE_ID,
                            req.sku_id,
                            norm_size,
                        )
                        stock_decremented = updated is not None
                        released = await conn.fetchrow(
                            """
                            DELETE FROM stock_reservations
                            WHERE reservation_id = (
                                SELECT reservation_id FROM stock_reservations
                                WHERE boutique_id = $1
                                  AND sku_id = $2
                                  AND size_code = $3
                                  AND client_token = $4
                                  AND expires_at > NOW()
                                ORDER BY created_at ASC
                                LIMIT 1
                            )
                            RETURNING reservation_id
                            """,
                            BOUTIQUE_ID,
                            req.sku_id,
                            norm_size,
                            req.client_token,
                        )
                        reservation_released = released is not None
        else:
            now = datetime.datetime.now(datetime.timezone.utc)
            async with self._lock:
                self._seq_counter += 1
                self._events.append(
                    {
                        "seq": self._seq_counter,
                        "event_id": str(ev_id),
                        "client_token": req.client_token,
                        "boutique_id": BOUTIQUE_ID,
                        "sku_id": req.sku_id,
                        "event_type": req.event_type,
                        "size_code": norm_size,
                        "is_gift": req.is_gift,
                        "event_week": wk,
                    }
                )
                if req.event_type == "SOLD":
                    inv = self._inventory.get((req.sku_id, norm_size))
                    if inv is not None and int(inv["stock_qty"]) > 0:
                        inv["stock_qty"] = int(inv["stock_qty"]) - 1
                        stock_decremented = True
                    for idx, r in enumerate(self._reservations):
                        if (
                            r["sku_id"] == req.sku_id
                            and r["size_code"] == norm_size
                            and r["client_token"] == req.client_token
                            and r["expires_at"] > now
                        ):
                            self._reservations.pop(idx)
                            reservation_released = True
                            break

        return {
            "event_id": str(ev_id),
            "client_token": req.client_token,
            "sku_id": req.sku_id,
            "size_code": norm_size,
            "event_type": req.event_type,
            "event_week": wk.isoformat(),
            "stock_decremented": stock_decremented,
            "reservation_released": reservation_released,
            "privacy_note": "Week-coarsened append-only event recorded with zero raw PII.",
        }

    async def erase_client(self, client_token: str) -> Dict[str, Any]:
        """GDPR Art. 17 hard erasure tombstone: purges events & active soft-locks immediately."""
        if self.pool is not None:
            async with self.pool.acquire() as conn:
                async with conn.transaction():
                    await conn.execute(
                        "INSERT INTO erasure_tombstones (client_token) VALUES ($1) ON CONFLICT DO NOTHING",
                        client_token,
                    )
                    deleted_events = await conn.execute(
                        "DELETE FROM client_events WHERE client_token = $1", client_token
                    )
                    await conn.execute(
                        "DELETE FROM stock_reservations WHERE client_token = $1", client_token
                    )
                    status_msg = str(deleted_events)
        else:
            async with self._lock:
                self._erased_tokens.add(client_token)
                before = len(self._events)
                self._events = [e for e in self._events if e["client_token"] != client_token]
                self._reservations = [r for r in self._reservations if r["client_token"] != client_token]
                status_msg = f"DELETE {before - len(self._events)}"

        return {
            "client_token": client_token,
            "erased": True,
            "purge_result": status_msg,
        }


store = EdgeStore()


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    await store.startup()
    yield
    await store.shutdown()


app = FastAPI(
    title="Silent Concierge v5.2 — Edge Clienteling API",
    version="5.2.0",
    description="Zero-PII sub-50ms luxury recommendation engine (Whitened FashionCLIP + 6D Gower).",
    lifespan=lifespan,
)


# ==============================================================================
# 4. API-ENFORCED SERIALIZATION (CLIENT-SAFE LOOKBOOK STRIPPING)
# ==============================================================================
def _serialize_card(
    rec: Dict[str, Any],
    rank_pos: int,
    client_safe_lookbook: bool,
    fit_notes: Dict[str, str],
) -> Dict[str, Any]:
    base_card: Dict[str, Any] = {
        "rank": rank_pos,
        "sku_id": rec["sku_id"],
        "name": rec["name"],
        "world": rec["world"],
        "category": rec["category"],
        "sub_category": rec["sub_category"],
        "origin": rec["origin"],
        "colorway": rec["colorway"],
        "price_eur": rec["price"],
        "description": rec["description"],
    }
    if client_safe_lookbook:
        # Strict shoulder-surfing protection: zero scores, stock bins, or internal notes leave the API
        return base_card

    base_card.update(
        {
            "salon_slot_label": rec.get("salon_slot_label"),
            "salon_slot_reason": rec.get("salon_slot_reason"),
            "rank_score_pct": rec["rank_score_pct"],
            "aesthetic_fit_pct": rec["aesthetic_fit_pct"],
            "visual_sim_pct": rec["visual_sim_pct"],
            "anchor_sku_id": rec["anchor_item"]["sku_id"],
            "anchor_name": rec["anchor_item"]["name"],
            "already_owned": rec["already_owned"],
            "suppressed_exact_pass": rec["is_disliked"],
            "checked_size": rec.get("checked_size"),
            "bin_location": rec["bin_location"],
            "available_qty": rec["available_qty"],
            "stock_qty": rec["stock_qty"],
            "rfid_last_seen_mins": rec["rfid_last_seen_mins"],
            "rfid_risk": rec["rfid_risk"],
            "fit_advisory": fit_notes.get(rec["sku_id"]),
        }
    )
    return base_card


# ==============================================================================
# 5. PRODUCTION EDGE ENDPOINTS
# ==============================================================================
@app.get("/")
async def root_info() -> Dict[str, Any]:
    return {
        "service": "Silent Concierge v5.2 Edge API",
        "boutique_id": BOUTIQUE_ID,
        "storage_mode": store.storage_mode,
        "db_status_note": store.db_status_note,
        "docs_url": "/docs",
        "health_url": "/health",
    }


@app.get("/health")
async def health_check() -> Dict[str, Any]:
    return {
        "status": "ok",
        "boutique_id": BOUTIQUE_ID,
        "storage_mode": store.storage_mode,
        "db_status_note": store.db_status_note,
        "catalog_skus": len(store.catalog),
        "fashionclip_whitened_skus": store.whitened_emb_count,
        "default_repulsion_gamma": 0.0,
        "auth_enforced": True,
    }


@app.post("/walkin", dependencies=[Depends(verify_api_key)])
async def salon_walkin(req: WalkinRequest) -> Dict[str, Any]:
    t0 = time.perf_counter_ns()
    if await store.is_erased(req.client_token):
        raise HTTPException(
            status_code=status.HTTP_410_GONE,
            detail="Client token erased under GDPR Art. 17 tombstone.",
        )

    purchases, suppressed, _ = await store.load_client_state(req.client_token)
    active_personal = [p for p in purchases if not p.get("is_gift", False)]
    latency_ms = round((time.perf_counter_ns() - t0) / 1e6, 3)

    return {
        "boutique_id": BOUTIQUE_ID,
        "salon_zone": req.salon_zone,
        "trigger_mode": req.trigger_mode,
        "client_token": req.client_token,
        "active_wardrobe_count": len(active_personal),
        "quarantined_gift_count": len(purchases) - len(active_personal),
        "suppressed_sku_count": len(suppressed),
        "cold_start_client": len(active_personal) == 0,
        "latency_ms": latency_ms,
    }


@app.post("/recommend/global", dependencies=[Depends(verify_api_key)])
async def recommend_global(req: GlobalRecommendRequest) -> Dict[str, Any]:
    t0 = time.perf_counter_ns()
    if await store.is_erased(req.client_token):
        raise HTTPException(status_code=status.HTTP_410_GONE, detail="Client token erased (GDPR Art. 17).")

    purchases, suppressed, fit_notes = await store.load_client_state(
        req.client_token, requested_size=req.requested_size
    )
    reservations = await store.get_active_reservations_map(requested_size=req.requested_size)
    candidate_pool = await store.get_live_catalog_pool(requested_size=req.requested_size)

    out = run_challenger_engine(
        purchases=purchases,
        candidate_pool=candidate_pool,
        disliked_items=suppressed,
        reservations=reservations,
        target_worlds=req.target_worlds,
        top_k=req.top_k,
        enable_recency_decay=req.enable_recency_decay,
        fixed_season_scope=False,
        use_ppmi_in_taste=False,
        repulsion_gamma=0.0,  # Exact-SKU suppression only; zero blind neighbor collateral damage
    )
    if out.get("no_personal_signal"):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="No active personal purchase history found for this client_token (cold-start hero fallback required).",
        )

    total_ms = round((time.perf_counter_ns() - t0) / 1e6, 3)
    return {
        "client_token": req.client_token,
        "requested_size": req.requested_size,
        "client_safe_lookbook": req.client_safe_lookbook,
        "engine_latency_ms": out["latency_ms"],
        "total_endpoint_ms": total_ms,
        "using_whitened_fashionclip": out["whitened_embeddings"],
        "salon_edit_3": [
            _serialize_card(r, i + 1, req.client_safe_lookbook, fit_notes)
            for i, r in enumerate(out["salon_edit_3"])
        ],
        "top_k": [
            _serialize_card(r, i + 1, req.client_safe_lookbook, fit_notes)
            for i, r in enumerate(out["top_k"])
        ],
    }


@app.post("/recommend/section", dependencies=[Depends(verify_api_key)])
async def recommend_section(req: SectionRecommendRequest) -> Dict[str, Any]:
    t0 = time.perf_counter_ns()
    if await store.is_erased(req.client_token):
        raise HTTPException(status_code=status.HTTP_410_GONE, detail="Client token erased (GDPR Art. 17).")

    valid_sections = SEASONAL_WORLDS if req.section_field == "world" else DEPARTMENTS
    if req.section_value is not None and req.section_value not in valid_sections:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid {req.section_field} '{req.section_value}'. Valid values: {valid_sections}",
        )

    purchases, suppressed, fit_notes = await store.load_client_state(
        req.client_token, requested_size=req.requested_size
    )
    reservations = await store.get_active_reservations_map(requested_size=req.requested_size)
    candidate_pool = await store.get_live_catalog_pool(requested_size=req.requested_size)
    target_sections = [req.section_value] if req.section_value is not None else valid_sections

    sections_payload: Dict[str, Any] = {}
    for sec in target_sections:
        sec_pool = [c for c in candidate_pool if c.get(req.section_field) == sec]
        out = run_challenger_engine(
            purchases=purchases,
            candidate_pool=sec_pool,
            disliked_items=suppressed,
            reservations=reservations,
            top_k=min(req.top_k, len(sec_pool)),
            enable_recency_decay=req.enable_recency_decay,
            fixed_season_scope=(req.section_field == "world"),
            use_ppmi_in_taste=False,
            repulsion_gamma=0.0,  # Exact-SKU suppression only
        )
        if out.get("no_personal_signal"):
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail="No active personal purchase history found for this client_token.",
            )
        sections_payload[sec] = {
            "pool_size": len(sec_pool),
            "engine_latency_ms": out["latency_ms"],
            "ranked_items": [
                _serialize_card(r, i + 1, req.client_safe_lookbook, fit_notes)
                for i, r in enumerate(out["ranked_all"][: req.top_k])
            ],
        }

    total_ms = round((time.perf_counter_ns() - t0) / 1e6, 3)
    return {
        "client_token": req.client_token,
        "requested_size": req.requested_size,
        "section_field": req.section_field,
        "client_safe_lookbook": req.client_safe_lookbook,
        "total_endpoint_ms": total_ms,
        "sections": sections_payload,
    }


@app.post("/reserve", dependencies=[Depends(verify_api_key)])
async def reserve_for_salon(req: ReserveRequest) -> Dict[str, Any]:
    return await store.reserve_sku_atomic(
        req.client_token, req.sku_id, req.size_code, req.sa_terminal_id
    )


@app.post("/outcome", dependencies=[Depends(verify_api_key)])
async def log_floor_outcome(req: OutcomeRequest) -> Dict[str, Any]:
    return await store.record_event(req)


@app.post("/erasure", dependencies=[Depends(verify_api_key)])
async def gdpr_erasure(req: ErasureRequest) -> Dict[str, Any]:
    return await store.erase_client(req.client_token)