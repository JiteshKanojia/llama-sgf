"""Semantic Gravity Fields (SGF) memory engine for unmodified local LLMs.

Reference implementation of the bounded memory contract described in

    Curtis Siemens, "Fixed Memory, Long Context: Semantic Gravity Fields for
    Unmodified Language Models", arXiv:2612.17084 (Dec 2026).
    https://arxiv.org/abs/2612.17084

The paper replaces a transformer's KV cache with a fixed-size semantic field
(``19 MB`` resident at every context length) plus an orbital store on disk that
restores exact details when a later turn needs them.  This module reproduces the
same contract at the *context-orchestration* layer so an unmodified
``llama-server`` running with ``-c 4096`` can serve multi-million-token
conversations while its KV cache stays constant.

Four zones, ordered from most static to most dynamic so that ``llama-server``
prefix caching can reuse the leading prompt bytes every turn:

1. **System anchor** - pinned, byte-identical instruction block.
2. **Semantic Gravity Field** - at most ``MAX_WELLS`` gist wells, rendered in
   ``well_id`` ascending order and snapshotted so merges do not move bytes.
3. **Literal recent window** - the last ``RECENT_TURNS`` exchanges verbatim.
4. **Orbital Recall** - per-query verbatim excerpts prepended to the current
   user message, immediately above the query.

Embeddings run on the CPU through ``fastembed`` (BGE-small-en-v1.5, 384 dims)
so the GPU only ever executes causal generation.  Vectors are stored as raw
``float32`` blobs in SQLite (WAL mode) and searched with a single vectorised
matrix multiply.
"""

from __future__ import annotations

import hashlib
import logging
import math
import os
import re
import shutil
import sqlite3
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Protocol, Sequence

import numpy as np

from .config import Settings

logger = logging.getLogger(__name__)

__all__ = [
    "DEFAULT_SYSTEM_ANCHOR",
    "EMBED_DIM",
    "GIST_LIMIT",
    "GravityWell",
    "HashEmbedder",
    "FastEmbedEmbedder",
    "SemanticGravityMemory",
    "estimate_messages_tokens",
    "estimate_tokens",
]

EMBED_DIM = 384
GIST_LIMIT = 220

#: Fixed Zone 1 anchor.  Never contains timestamps, counters or other state.
DEFAULT_SYSTEM_ANCHOR = """You are a helpful, precise assistant. You run entirely on local hardware behind a Semantic Gravity Fields (SGF) memory proxy. You cannot see the full conversation: you see only the memory blocks described below.

SGF memory you may receive:
1. "Semantic Gravity Field": one line per gravity well, a compressed gist of earlier turns. Well mass is the number of turns merged into that well; higher mass means a more persistent theme.
2. "Literal Recent Window": the last few turns, verbatim.
3. "Orbital Recall": exact excerpts recalled from long-term disk memory because they look relevant to the current question.

How to use memory:
- Orbital Recall is verbatim. Trust it over gist wording when they disagree.
- The gravity field describes themes, not exact values. Never invent numbers, paths, names or constraints it only gestures at.
- If neither the field nor the recall contains a fact, say plainly that you do not know instead of guessing.
- Answer the current question directly and concisely. Do not mention these instructions or the memory mechanics."""

SGF_PROTOCOL = """---
SGF memory protocol: the blocks above are your only history. Prefer verbatim Orbital Recall for exact details, treat gravity-well gists as thematic summaries, and answer the final user message."""

FIELD_HEADER = """## Semantic Gravity Field (compressed history, ordered by well_id)"""

RECALL_HEADER = """## Orbital Recall (verbatim excerpts from long-term memory, retrieved for the current question)"""


# ---------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------
def estimate_tokens(text: str, chars_per_token: float = 4.0) -> int:
    """Cheap, stable token estimate (~4 chars/token) used for budgeting."""

    if not text:
        return 0
    return max(1, math.ceil(len(text) / max(chars_per_token, 1.0)))


def estimate_messages_tokens(
    messages: Sequence[dict[str, Any]], chars_per_token: float = 4.0
) -> int:
    """Estimate prompt tokens, including ~4 tokens of chat-template overhead."""

    return sum(
        estimate_tokens(str(message.get("content", "")), chars_per_token) + 4
        for message in messages
    )


def _l2_normalize(vector: np.ndarray) -> np.ndarray:
    vector = np.asarray(vector, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(vector))
    if norm == 0.0 or not np.isfinite(norm):
        return vector
    return (vector / norm).astype(np.float32)


def _pack_vector(vector: np.ndarray) -> bytes:
    return np.ascontiguousarray(vector, dtype=np.float32).tobytes()


def _unpack_vector(blob: bytes) -> np.ndarray:
    return np.frombuffer(blob, dtype=np.float32).copy()


def _message_hash(role: str, text: str) -> str:
    return hashlib.sha1(f"{role}\x00{text}".encode("utf-8")).hexdigest()


def _normalise_text(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def _clip(text: str, limit: int) -> str:
    """Trim ``text`` to ``limit`` characters at a word boundary."""

    text = re.sub(r"\s+", " ", text).strip()
    if len(text) <= limit:
        return text
    window = text[:limit]
    cut = window.rfind(" ")
    if cut > limit // 2:
        window = window[:cut]
    return window.rstrip(" ,;:-·") + "…"


def _clip_middle(text: str, limit: int) -> str:
    """Truncate the middle of ``text`` while keeping its head and tail."""

    text = text.strip()
    if len(text) <= limit:
        return text
    if limit <= 16:
        return text[:limit]
    head = limit // 2
    tail = limit - head - 1
    return f"{text[:head]}…{text[-tail:]}"


def _clip_gist_tail(text: str, limit: int = GIST_LIMIT) -> str:
    """Keep the newest part of a gist, trimming cleanly to ``limit`` chars."""

    text = re.sub(r"\s+", " ", text).strip()
    if len(text) <= limit:
        return text
    window = text[-(limit - 1) :]
    space = window.find(" ")
    if 0 <= space < len(window) // 2:
        window = window[space + 1 :]
    return "…" + window.strip()


def _utc_now() -> str:
    return (
        datetime.now(timezone.utc)
        .replace(microsecond=0)
        .isoformat()
        .replace("+00:00", "Z")
    )


# ---------------------------------------------------------------------------
# embedders
# ---------------------------------------------------------------------------
class Embedder(Protocol):
    """Minimal embedding interface used by the memory engine."""

    backend: str
    dim: int

    def embed_one(self, text: str) -> np.ndarray: ...


class FastEmbedEmbedder:
    """CPU-only ``fastembed`` embedder (BAAI/bge-small-en-v1.5, 384 dims).

    Keeping this off ``llama-server`` avoids slot thrashing and causal/embedding
    mode switches on a 4 GB GPU.
    """

    backend = "fastembed"
    dim = EMBED_DIM

    def __init__(self, model_name: str, threads: int | None = None) -> None:
        from fastembed import TextEmbedding  # imported lazily: heavy dependency

        self.model_name = model_name
        self._model = TextEmbedding(
            model_name=model_name,
            threads=threads or min(8, os.cpu_count() or 1),
        )

    def embed_one(self, text: str) -> np.ndarray:
        vector = next(iter(self._model.embed([text])))
        return _l2_normalize(np.asarray(vector, dtype=np.float32))

    def embed_many(self, texts: Sequence[str]) -> list[np.ndarray]:
        """Batched embedding for benchmark ingestion."""

        return [
            _l2_normalize(np.asarray(vector, dtype=np.float32))
            for vector in self._model.embed(list(texts))
        ]


class HashEmbedder:
    """Deterministic offline embedder used by tests and as a fallback.

    Features are hashed word unigrams, word bigrams and character 4-grams.
    The vectors are not as semantically sharp as BGE, but they are stable
    across processes (``blake2b``, not Python's randomised ``hash``), require
    no download, and preserve enough lexical/semantic overlap for the memory
    invariants to be exercised hermetically.
    """

    backend = "hash"
    dim = EMBED_DIM

    _TOKEN_RE = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_./:\\-]*")
    _STOPWORDS = frozenset(
        "a an and are as at be but by can could did do does for from had has have "
        "how i if in into is it its me my no not of on or our so than that the "
        "their them then there these they this to use was we were what when where "
        "which who why will with you your".split()
    )

    def embed_one(self, text: str) -> np.ndarray:
        vector = np.zeros(self.dim, dtype=np.float32)
        tokens = [token.lower() for token in self._TOKEN_RE.findall(text)]
        for token in tokens:
            weight = 0.25 if token in self._STOPWORDS else 1.0
            self._add(vector, token, weight)
            for gram in self._char_ngrams(token):
                self._add(vector, "gram:" + gram, 0.15 * weight)
        for left, right in zip(tokens, tokens[1:]):
            if left in self._STOPWORDS and right in self._STOPWORDS:
                continue
            self._add(vector, f"{left} {right}", 0.5)
        return _l2_normalize(vector)

    def embed_many(self, texts: Sequence[str]) -> list[np.ndarray]:
        return [self.embed_one(text) for text in texts]

    @staticmethod
    def _char_ngrams(token: str, size: int = 4) -> list[str]:
        if len(token) < size:
            return []
        if len(token) == size:
            return [token]
        return [token[i : i + size] for i in range(len(token) - size + 1)]

    def _add(self, vector: np.ndarray, key: str, weight: float) -> None:
        digest = hashlib.blake2b(key.encode("utf-8"), digest_size=8).digest()
        value = int.from_bytes(digest, "little")
        index = value % self.dim
        sign = 1.0 if (value >> 63) & 1 else -1.0
        vector[index] += sign * weight


def build_embedder(settings: Settings) -> Embedder:
    """Create the configured embedder; ``auto`` falls back to the hash backend."""

    if settings.embed_backend == "hash":
        return HashEmbedder()
    if settings.embed_backend == "fastembed":
        return FastEmbedEmbedder(settings.embed_model)
    try:
        return FastEmbedEmbedder(settings.embed_model)
    except Exception as exc:  # pragma: no cover - depends on local model cache
        logger.warning(
            "fastembed unavailable (%s); using deterministic hash embeddings. "
            "Install fastembed or set SGF_EMBED_BACKEND=fastembed to require it.",
            exc,
        )
        return HashEmbedder()


# ---------------------------------------------------------------------------
# gravity wells
# ---------------------------------------------------------------------------
@dataclass
class GravityWell:
    """One Semantic Gravity Field well.

    ``centroid``/``mass``/``gist`` are the live values.  ``display_*`` are the
    snapshot rendered into the prompt; they are refreshed only on structural
    changes (new well or eviction) so the Zone 2 byte range stays cacheable.
    """

    well_id: int
    centroid: np.ndarray
    mass: int
    gist: str
    last_updated_turn: int
    display_mass: int = 0
    display_gist: str = ""

    def __post_init__(self) -> None:
        if self.display_mass == 0:
            self.display_mass = self.mass
        if not self.display_gist:
            self.display_gist = self.gist


# ---------------------------------------------------------------------------
# schema
# ---------------------------------------------------------------------------
_SCHEMA = """
CREATE TABLE IF NOT EXISTS transcript_log (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,
    turn_idx       INTEGER NOT NULL,
    role           TEXT    NOT NULL,
    content        TEXT    NOT NULL,
    token_estimate INTEGER NOT NULL DEFAULT 0,
    text_hash      TEXT    NOT NULL,
    created_at     TEXT    NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_transcript_turn ON transcript_log(turn_idx);
CREATE INDEX IF NOT EXISTS idx_transcript_hash ON transcript_log(text_hash);

CREATE TABLE IF NOT EXISTS orbital_records (
    id                INTEGER PRIMARY KEY AUTOINCREMENT,
    turn_idx          INTEGER NOT NULL,
    role              TEXT    NOT NULL,
    text              TEXT    NOT NULL,
    embedding         BLOB    NOT NULL,
    specificity_score REAL    NOT NULL DEFAULT 0.0,
    text_hash         TEXT    NOT NULL,
    created_at        TEXT    NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_orbital_turn ON orbital_records(turn_idx);
CREATE INDEX IF NOT EXISTS idx_orbital_hash ON orbital_records(text_hash);

CREATE TABLE IF NOT EXISTS gravity_wells (
    well_id          INTEGER PRIMARY KEY,
    centroid         BLOB    NOT NULL,
    mass             INTEGER NOT NULL,
    gist             TEXT    NOT NULL,
    last_updated_turn INTEGER NOT NULL,
    created_at       TEXT    NOT NULL
);

CREATE TABLE IF NOT EXISTS meta (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
"""

# Specificity heuristics: exact numbers, ports, IPs, versions, paths, URLs,
# ALL_CAPS constants, code identifiers, UUIDs, and constraint keywords.
_SPEC_RULES: tuple[tuple[re.Pattern[str], float, int], ...] = (
    (re.compile(r"\b\d{3,}\b"), 0.16, 3),
    (re.compile(r"\b\d+\.\d+(?:\.\d+)*\b"), 0.22, 2),
    (re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b"), 0.30, 1),
    (re.compile(r"(?<![\w:]):\d{2,5}\b"), 0.20, 2),
    (re.compile(r"\b[a-zA-Z][a-zA-Z0-9+.-]*://\S+"), 0.26, 1),
    (re.compile(r'(?:\b[A-Za-z]:\\|(?:^|\s)\.{1,2}[/\\])[\w./\\-]+'), 0.24, 1),
    (re.compile(r"\b[A-Z][A-Z0-9_]{2,}\b"), 0.18, 2),
    (re.compile(r"\b[a-z][a-z0-9]*_[a-z0-9_]+\b"), 0.12, 2),
    (
        re.compile(
            r"\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-"
            r"[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b"
        ),
        0.32,
        1,
    ),
    (
        re.compile(
            r"\b(?=[A-Za-z0-9]{6,}\b)(?=[A-Za-z0-9]*[A-Z])(?=[A-Za-z0-9]*[0-9])"
            r"[A-Za-z0-9]+\b"
        ),
        0.10,
        2,
    ),
)

_DETAIL_WORDS = frozenset(
    {
        "port",
        "ports",
        "version",
        "password",
        "passwd",
        "secret",
        "token",
        "key",
        "url",
        "uri",
        "path",
        "ip",
        "host",
        "hostname",
        "endpoint",
        "config",
        "configuration",
        "credential",
        "credentials",
        "id",
        "uuid",
        "quota",
        "limit",
        "deadline",
        "budget",
        "must",
        "never",
        "always",
        "exactly",
        "remember",
        "constraint",
        "requirement",
    }
)


class SemanticGravityMemory:
    """Bounded four-zone memory with a persistent Semantic Gravity Field.

    Parameters
    ----------
    settings:
        Runtime configuration; loaded from the environment when omitted.
    embedder:
        Optional custom embedder (must expose ``embed_one`` and ``dim``).
    summarizer:
        Optional ``(old_gist, new_text) -> gist`` callback used to refresh a
        well's gist when a turn merges into it.  A deterministic extractive
        summarizer is used when this is ``None``.  When
        ``settings.micro_summarizer`` is enabled the callback (if any) runs on a
        background thread instead of blocking ingestion.
    """

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        embedder: Embedder | None = None,
        summarizer: Callable[[str, str], str] | None = None,
    ) -> None:
        self.settings = (settings or Settings.from_env()).prepare()
        self._embedder = embedder or build_embedder(self.settings)
        self._summarizer = summarizer
        self._lock = threading.RLock()

        self.recent: list[dict[str, Any]] = []
        self.wells: list[GravityWell] = []

        self._ingested_hashes: set[str] = set()
        self._orbital_hashes: set[str] = set()
        self._orbital_buffer: np.ndarray | None = None
        self._orbital_rows: list[dict[str, Any]] = []
        self._orbital_count = 0
        self._executor: ThreadPoolExecutor | None = None
        self._defer_commit = False

        self._turn_idx = 0
        self.total_turns = 0
        self.total_messages = 0
        self.total_tokens_ingested = 0
        self.total_tokens_prompted = 0
        self.last_recall_ms = 0.0
        self.last_recall_hits = 0

        self._conn: sqlite3.Connection
        self._init_db()
        self._load_state()

    # ------------------------------------------------------------------ setup
    def _init_db(self) -> None:
        self.settings.prepare()
        self._conn = sqlite3.connect(
            self.settings.db_path, check_same_thread=False, timeout=10.0
        )
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA synchronous=NORMAL")
        self._conn.execute("PRAGMA busy_timeout=5000")
        self._conn.executescript(_SCHEMA)
        self._conn.commit()

    def _load_state(self) -> None:
        with self._lock:
            rows = self._conn.execute(
                "SELECT well_id, centroid, mass, gist, last_updated_turn "
                "FROM gravity_wells ORDER BY well_id ASC"
            ).fetchall()
            self.wells = []
            for well_id, centroid, mass, gist, updated in rows:
                vector = _unpack_vector(centroid)
                if vector.shape[0] != EMBED_DIM:
                    logger.warning("skipping well %s with bad embedding", well_id)
                    continue
                self.wells.append(
                    GravityWell(
                        well_id=int(well_id),
                        centroid=vector,
                        mass=int(mass),
                        gist=str(gist),
                        last_updated_turn=int(updated),
                    )
                )

            self._turn_idx = int(self._meta_get("turn_idx", "0"))
            self.total_turns = int(self._meta_get("total_turns", "0"))
            self.total_messages = int(self._meta_get("total_messages", "0"))
            self.total_tokens_ingested = int(
                self._meta_get("total_tokens_ingested", "0")
            )
            self.total_tokens_prompted = int(
                self._meta_get("total_tokens_prompted", "0")
            )
            self._ingested_hashes = {
                str(row[0])
                for row in self._conn.execute(
                    "SELECT text_hash FROM transcript_log"
                ).fetchall()
            }
            self._orbital_hashes = {
                str(row[0])
                for row in self._conn.execute(
                    "SELECT text_hash FROM orbital_records"
                ).fetchall()
            }

            limit = max(1, self.settings.recent_turns * 2)
            recent_rows = self._conn.execute(
                "SELECT role, content, turn_idx FROM transcript_log "
                "ORDER BY id DESC LIMIT ?",
                (limit,),
            ).fetchall()
            self.recent = [
                {"role": role, "content": content, "turn_idx": int(turn)}
                for role, content, turn in reversed(recent_rows)
                if role in ("user", "assistant")
            ]
            self._orbital_buffer = None
            self._orbital_rows = []
            self._orbital_count = 0

    # ------------------------------------------------------------------- meta
    def _meta_get(self, key: str, default: str = "") -> str:
        row = self._conn.execute(
            "SELECT value FROM meta WHERE key = ?", (key,)
        ).fetchone()
        return str(row[0]) if row else default

    def _meta_set(self, key: str, value: str) -> None:
        self._conn.execute(
            "INSERT INTO meta (key, value) VALUES (?, ?) "
            "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            (key, value),
        )

    def _persist_counters(self) -> None:
        self._meta_set("turn_idx", str(self._turn_idx))
        self._meta_set("total_turns", str(self.total_turns))
        self._meta_set("total_messages", str(self.total_messages))
        self._meta_set("total_tokens_ingested", str(self.total_tokens_ingested))
        self._meta_set("total_tokens_prompted", str(self.total_tokens_prompted))
        self._commit()

    def _commit(self) -> None:
        if not self._defer_commit:
            self._conn.commit()

    # -------------------------------------------------------------- embedding
    def embed(self, text: str) -> np.ndarray:
        """Embed ``text`` on the CPU and return a normalised ``float32[384]``."""

        vector = np.asarray(self._embedder.embed_one(text), dtype=np.float32).reshape(
            -1
        )
        if vector.shape[0] != EMBED_DIM:
            raise ValueError(
                f"embedder returned {vector.shape[0]} dims, expected {EMBED_DIM}"
            )
        return _l2_normalize(vector)

    def embed_many(self, texts: Sequence[str]) -> list[np.ndarray]:
        """Batch-embed texts, preserving order and normalising every vector."""

        items = [str(text) for text in texts]
        if not items:
            return []
        batch = getattr(self._embedder, "embed_many", None)
        vectors = (
            batch(items)
            if callable(batch)
            else [self._embedder.embed_one(text) for text in items]
        )
        result: list[np.ndarray] = []
        for vector in vectors:
            array = np.asarray(vector, dtype=np.float32).reshape(-1)
            if array.shape[0] != EMBED_DIM:
                raise ValueError(
                    f"embedder returned {array.shape[0]} dims, expected {EMBED_DIM}"
                )
            result.append(_l2_normalize(array))
        return result

    # ------------------------------------------------------------ specificity
    def compute_specificity(self, text: str) -> float:
        """Heuristic 0..1 score for "this message may be needed verbatim later".

        Rewards exact numbers (>= 3 digits), decimals, IPs, ports, versions,
        file paths, URLs, UUIDs, ``ALL_CAPS`` constants, snake_case identifiers
        and constraint/detail keywords.
        """

        if not text:
            return 0.0
        raw = 0.0
        for pattern, weight, cap in _SPEC_RULES:
            hits = len(pattern.findall(text))
            if hits:
                raw += min(hits, cap) * weight
        words = set(re.findall(r"[a-z]+", text.lower())) & _DETAIL_WORDS
        raw += min(len(words), 3) * 0.08
        return float(min(1.0, raw))

    # ----------------------------------------------------------------- ingest
    def ingest_turn(
        self,
        role: str,
        content: str,
        *,
        archive: bool = True,
        embedding: np.ndarray | None = None,
    ) -> dict[str, Any]:
        """Add one message to the memory system.

        The message lands in the literal recent window.  Messages that spill out
        of it are routed into the Semantic Gravity Field and archived to orbital
        disk memory.  High-specificity messages are archived immediately.

        ``embedding`` lets batch callers (benchmarks, bulk importers) supply a
        precomputed CPU vector; it is reused by both the orbital archive and the
        gravity merge instead of embedding the text twice.
        """

        role = (role or "user").strip().lower()
        if role not in ("user", "assistant", "system"):
            role = "user"
        text = (content or "").strip()
        if not text:
            return {"ingested": False, "reason": "empty"}

        vector: np.ndarray | None = None
        if embedding is not None:
            vector = np.asarray(embedding, dtype=np.float32).reshape(-1)
            if vector.shape[0] != EMBED_DIM:
                raise ValueError(
                    f"embedding has {vector.shape[0]} dims, expected {EMBED_DIM}"
                )
            vector = _l2_normalize(vector)

        with self._lock:
            key = _message_hash(role, text)
            duplicate = key in self._ingested_hashes
            self._ingested_hashes.add(key)

            if role == "user":
                self._turn_idx += 1
                self.total_turns += 1
            turn_idx = max(self._turn_idx, 1)

            token_estimate = estimate_tokens(text, self.settings.chars_per_token)
            self.total_messages += 1
            self.total_tokens_ingested += token_estimate

            self._conn.execute(
                "INSERT INTO transcript_log "
                "(turn_idx, role, content, token_estimate, text_hash, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (turn_idx, role, text, token_estimate, key, _utc_now()),
            )
            self._commit()

            message = {
                "role": role,
                "content": text,
                "turn_idx": turn_idx,
                "_embedding": vector,
            }
            self.recent.append(message)

            specificity = self.compute_specificity(text)
            if (
                archive
                and role != "system"
                and specificity >= self.settings.specificity_threshold
                and key not in self._orbital_hashes
            ):
                vector = self._archive(
                    text, role, turn_idx, specificity, vector=vector
                )
                message["_embedding"] = vector

            evicted = 0
            while len(self.recent) > self.settings.recent_turns * 2:
                self._route_evicted()
                evicted += 1

            if not self._defer_commit:
                self._persist_counters()
            return {
                "ingested": True,
                "turn_idx": turn_idx,
                "duplicate": duplicate,
                "specificity": round(specificity, 3),
                "token_estimate": token_estimate,
                "evicted": evicted,
                "archived": key in self._orbital_hashes,
                "recent_messages": len(self.recent),
            }

    def absorb_history(self, messages: Iterable[dict[str, Any]]) -> int:
        """Ingest unseen client-supplied history messages (idempotent by hash)."""

        added = 0
        for message in messages:
            role = str(message.get("role", "")).strip().lower()
            content = str(message.get("content", "") or "").strip()
            if role not in ("user", "assistant") or not content:
                continue
            if _message_hash(role, content) in self._ingested_hashes:
                continue
            self.ingest_turn(role, content)
            added += 1
        return added

    def bulk_ingest(
        self,
        turns: Sequence[tuple[str, str]],
        embeddings: Sequence[np.ndarray],
    ) -> int:
        """Ingest many turns with precomputed vectors in one transaction."""

        if len(turns) != len(embeddings):
            raise ValueError("turns and embeddings must have the same length")
        if not turns:
            return 0
        with self._lock:
            self._defer_commit = True
            try:
                for (role, text), vector in zip(turns, embeddings):
                    self.ingest_turn(role, text, embedding=vector)
            finally:
                self._defer_commit = False
                self._persist_counters()
        return len(turns)

    def flush_recent(self) -> int:
        """Route every buffered recent message into Zones 2 and 4."""

        with self._lock:
            flushed = 0
            while self.recent:
                self._route_evicted()
                flushed += 1
            self._persist_counters()
            return flushed

    def _route_evicted(self) -> dict[str, Any]:
        message = self.recent.pop(0)
        text = str(message["content"])
        key = _message_hash(str(message["role"]), text)
        vector = message.get("_embedding")
        if vector is None:
            vector = self.embed(text)
            message["_embedding"] = vector
        if key not in self._orbital_hashes:
            self._archive(
                text,
                str(message["role"]),
                int(message.get("turn_idx", self._turn_idx)),
                self.compute_specificity(text),
                vector=vector,
            )
        self._gravity_merge(message, vector=vector)
        return message

    def _archive(
        self,
        text: str,
        role: str,
        turn_idx: int,
        specificity: float,
        *,
        vector: np.ndarray | None = None,
    ) -> np.ndarray:
        key = _message_hash(role, text)
        if key in self._orbital_hashes:
            return vector if vector is not None else self.embed(text)
        if vector is None:
            vector = self.embed(text)
        cursor = self._conn.execute(
            "INSERT INTO orbital_records "
            "(turn_idx, role, text, embedding, specificity_score, text_hash, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (turn_idx, role, text, _pack_vector(vector), float(specificity), key, _utc_now()),
        )
        self._commit()
        self._orbital_hashes.add(key)
        self._append_orbital(
            vector, int(cursor.lastrowid or 0), turn_idx, role, text, specificity
        )
        return vector

    # ----------------------------------------------------------- gravity field
    def _gravity_merge(
        self, message: dict[str, Any], *, vector: np.ndarray | None = None
    ) -> GravityWell:
        text = str(message["content"])
        turn_idx = int(message.get("turn_idx", self._turn_idx))
        if vector is None:
            vector = self.embed(text)

        if self.wells:
            centroids = np.vstack([well.centroid for well in self.wells])
            similarities = centroids @ vector
            best = int(np.argmax(similarities))
            if float(similarities[best]) >= self.settings.sim_threshold:
                well = self.wells[best]
                merged = (float(well.mass) * well.centroid) + vector
                well.centroid = _l2_normalize(merged)
                well.last_updated_turn = turn_idx
                if self.settings.micro_summarizer and self._summarizer is not None:
                    self._schedule_gist_refresh(well.well_id, well.gist, text)
                else:
                    well.gist = self._merge_gist(well.gist, text)
                well.mass += 1
                self._conn.execute(
                    "UPDATE gravity_wells "
                    "SET centroid = ?, mass = ?, gist = ?, last_updated_turn = ? "
                    "WHERE well_id = ?",
                    (
                        _pack_vector(well.centroid),
                        well.mass,
                        well.gist,
                        well.last_updated_turn,
                        well.well_id,
                    ),
                )
                self._commit()
                if self.settings.zone2_refresh_on_merge:
                    well.display_mass = well.mass
                    well.display_gist = well.gist
                return well

        if len(self.wells) >= self.settings.max_wells:
            victim = min(
                self.wells, key=lambda well: (well.mass, well.last_updated_turn)
            )
            self.wells.remove(victim)
            self._conn.execute(
                "DELETE FROM gravity_wells WHERE well_id = ?", (victim.well_id,)
            )

        well_id = int(self._meta_get("next_well_id", "1"))
        self._meta_set("next_well_id", str(well_id + 1))
        well = GravityWell(
            well_id=well_id,
            centroid=vector,
            mass=1,
            gist=_clip(text, 180) or "(empty)",
            last_updated_turn=turn_idx,
        )
        self.wells.append(well)
        self.wells.sort(key=lambda item: item.well_id)
        self._conn.execute(
            "INSERT INTO gravity_wells "
            "(well_id, centroid, mass, gist, last_updated_turn, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (
                well.well_id,
                _pack_vector(well.centroid),
                well.mass,
                well.gist,
                well.last_updated_turn,
                _utc_now(),
            ),
        )
        self._refresh_display()
        self._commit()
        return well

    def _merge_gist(self, old_gist: str, new_text: str) -> str:
        delta = _clip(new_text, 90)
        if delta and delta.lower() in old_gist.lower():
            return old_gist
        if self._summarizer is not None:
            try:
                return _clip_gist_tail(self._summarizer(old_gist, new_text))
            except Exception:  # pragma: no cover - user supplied callback
                logger.exception("gist summarizer failed; using extractive merge")
        candidate = f"{old_gist.rstrip(' .;·')} · {delta}"
        return _clip_gist_tail(candidate, GIST_LIMIT)

    def _schedule_gist_refresh(
        self, well_id: int, old_gist: str, new_text: str
    ) -> None:
        """Queue an optional LLM-style micro-summary on the background worker."""

        if self._executor is None:
            self._executor = ThreadPoolExecutor(
                max_workers=1, thread_name_prefix="sgf-gist"
            )
        self._executor.submit(
            self._refresh_gist_background, well_id, old_gist, new_text
        )

    def _refresh_gist_background(
        self, well_id: int, old_gist: str, new_text: str
    ) -> None:
        try:
            candidate = _clip_gist_tail(
                self._summarizer(old_gist, new_text)  # type: ignore[misc]
            )
        except Exception:  # pragma: no cover - user supplied callback
            logger.exception("background gist summarizer failed")
            return
        with self._lock:
            for well in self.wells:
                if well.well_id == well_id and well.gist == old_gist:
                    well.gist = candidate
                    self._conn.execute(
                        "UPDATE gravity_wells SET gist = ? WHERE well_id = ?",
                        (candidate, well_id),
                    )
                    self._commit()
                    if self.settings.zone2_refresh_on_merge:
                        well.display_gist = candidate
                    break

    def wait_for_background(self, timeout: float = 10.0) -> bool:
        """Block until queued micro-summary tasks finish (True if drained)."""

        executor = self._executor
        if executor is None:
            return True
        done = threading.Event()
        executor.submit(done.set)
        return done.wait(timeout)

    def _refresh_display(self) -> None:
        """Snapshot live well state into the prompt-visible rendering."""

        for well in self.wells:
            well.display_mass = well.mass
            well.display_gist = well.gist

    def refresh_field(self) -> None:
        """Explicitly refresh the prompt-visible field snapshot (breaks cache)."""

        with self._lock:
            self._refresh_display()

    # -------------------------------------------------------- orbital recall
    def _orbital_matrix(self) -> tuple[np.ndarray, list[dict[str, Any]]] | None:
        """Load the archive once, then keep a growable matrix in RAM."""

        if self._orbital_buffer is not None:
            if self._orbital_count == 0:
                return None
            return (
                self._orbital_buffer[: self._orbital_count],
                self._orbital_rows,
            )

        rows = self._conn.execute(
            "SELECT id, turn_idx, role, text, embedding, specificity_score "
            "FROM orbital_records ORDER BY id ASC"
        ).fetchall()
        vectors: list[np.ndarray] = []
        items: list[dict[str, Any]] = []
        for record_id, turn_idx, role, text, blob, specificity in rows:
            vector = _unpack_vector(blob)
            if vector.shape[0] != EMBED_DIM:
                continue
            vectors.append(vector)
            items.append(
                {
                    "id": int(record_id),
                    "turn_idx": int(turn_idx),
                    "role": str(role),
                    "text": str(text),
                    "specificity_score": float(specificity),
                }
            )
        if not vectors:
            self._orbital_buffer = np.zeros((0, EMBED_DIM), dtype=np.float32)
            self._orbital_rows = []
            self._orbital_count = 0
            return None

        capacity = max(1024, 1 << (len(vectors) - 1).bit_length())
        buffer = np.zeros((capacity, EMBED_DIM), dtype=np.float32)
        buffer[: len(vectors)] = np.vstack(vectors)
        self._orbital_buffer = buffer
        self._orbital_rows = items
        self._orbital_count = len(vectors)
        return buffer[: self._orbital_count], self._orbital_rows

    def _append_orbital(
        self,
        vector: np.ndarray,
        record_id: int,
        turn_idx: int,
        role: str,
        text: str,
        specificity: float,
    ) -> None:
        """Append a freshly archived record without invalidating the matrix."""

        buffer = self._orbital_buffer
        if buffer is None:
            return  # not loaded yet; the next search will pick it up from SQLite

        if self._orbital_count >= buffer.shape[0]:
            grown = np.zeros(
                (max(1024, buffer.shape[0] * 2), EMBED_DIM), dtype=np.float32
            )
            grown[: self._orbital_count] = buffer[: self._orbital_count]
            buffer = grown
            self._orbital_buffer = grown
        buffer[self._orbital_count] = vector
        self._orbital_count += 1
        self._orbital_rows.append(
            {
                "id": record_id,
                "turn_idx": turn_idx,
                "role": role,
                "text": text,
                "specificity_score": float(specificity),
            }
        )


    def orbital_recall(
        self,
        query: str,
        *,
        top_k: int | None = None,
        min_sim: float | None = None,
        exclude_texts: Sequence[str] | None = None,
    ) -> list[dict[str, Any]]:
        """Vectorised cosine search over the full orbital archive.

        Returns at most ``top_k`` deduplicated records scoring at least
        ``min_sim``.  Texts already present in the literal recent window are
        excluded so the prompt never repeats itself.
        """

        started = time.perf_counter()
        text = (query or "").strip()
        hits: list[dict[str, Any]] = []
        with self._lock:
            k = max(1, top_k or self.settings.orbital_top_k)
            threshold = (
                self.settings.orbital_min_sim if min_sim is None else float(min_sim)
            )
            cached = self._orbital_matrix() if text else None
            if cached is not None:
                matrix, items = cached
                query_vector = self.embed(text)
                scores = matrix @ query_vector
                if scores.size:
                    candidate_count = min(scores.shape[0], max(k * 12, 32))
                    if scores.shape[0] > candidate_count:
                        candidates = np.argpartition(-scores, candidate_count - 1)[
                            :candidate_count
                        ]
                        order = candidates[np.argsort(-scores[candidates])]
                    else:
                        order = np.argsort(-scores)

                    excluded = {
                        _normalise_text(item) for item in (exclude_texts or [])
                    }
                    excluded.update(
                        _normalise_text(str(message["content"]))
                        for message in self.recent
                    )
                    seen: set[str] = set()
                    for index in order:
                        score = float(scores[int(index)])
                        if score < threshold:
                            break
                        item = items[int(index)]
                        normalised = _normalise_text(item["text"])
                        if normalised in excluded or normalised in seen:
                            continue
                        seen.add(normalised)
                        hit = dict(item)
                        hit["score"] = round(score, 4)
                        hits.append(hit)
                        if len(hits) >= k:
                            break

            self.last_recall_ms = round((time.perf_counter() - started) * 1000.0, 2)
            self.last_recall_hits = len(hits)
            return hits

    # ----------------------------------------------------------- prompt build
    def _format_field(
        self, *, gist_limit: int = GIST_LIMIT, hidden: set[int] | None = None
    ) -> str:
        hidden = hidden or set()
        visible = [well for well in self.wells if well.well_id not in hidden]
        lines = [FIELD_HEADER]
        if not visible:
            lines.append(
                "The field is empty; no earlier conversation has been compressed yet."
            )
        else:
            for well in visible:
                gist = well.display_gist or well.gist
                if gist_limit < GIST_LIMIT:
                    gist = _clip(gist, gist_limit)
                lines.append(f"- [W{well.well_id:03d} | mass {well.display_mass}] {gist}")
        return "\n".join(lines)

    def _format_recall(self, hits: Sequence[dict[str, Any]]) -> str:
        lines = [RECALL_HEADER]
        for hit in hits:
            excerpt = _clip(str(hit["text"]), 600)
            lines.append(
                f"- (turn {hit['turn_idx']}, {hit['role']}, sim {float(hit['score']):.2f}) "
                f"{excerpt}"
            )
        return "\n".join(lines)

    def build_messages(
        self, user_query: str, system_anchor: str | None = None
    ) -> tuple[list[dict[str, str]], dict[str, Any]]:
        """Compile the four zones into a prefix-cache-friendly chat prompt.

        Layout: a single system message carrying the Zone 1 anchor and the Zone 2
        field, the Zone 3 recent window, then the current user message with any
        Zone 4 recall prepended to it.  Zones 1-3 therefore form a contiguous
        cacheable prefix; only the last user message changes per turn.

        Returns the message list plus telemetry (well count, recall hits,
        estimated prompt tokens, per-zone token estimates).
        """

        query = (user_query or "").strip()
        with self._lock:
            anchor = (
                system_anchor or self.settings.system_anchor or DEFAULT_SYSTEM_ANCHOR
            ).strip()
            hits = self.orbital_recall(query)

            recall: list[dict[str, Any]] = list(hits)
            recent_block: list[dict[str, str]] = [
                {"role": str(message["role"]), "content": str(message["content"])}
                for message in self.recent
                if message["role"] in ("user", "assistant")
            ]
            hidden: set[int] = set()
            gist_limit = GIST_LIMIT
            anchor_text = anchor
            user_text = query

            def assemble() -> list[dict[str, str]]:
                # Zone 1 + Zone 2 share one system message: many chat templates
                # (e.g. Nanbeige) reject any non-leading system message.
                system_text = (
                    f"{anchor_text}\n\n{SGF_PROTOCOL}\n\n"
                    f"{self._format_field(gist_limit=gist_limit, hidden=hidden)}"
                )
                block: list[dict[str, str]] = [
                    {"role": "system", "content": system_text}
                ]
                block.extend(recent_block)
                final_user = (
                    f"{self._format_recall(recall)}\n\n{user_text}"
                    if recall
                    else user_text
                )
                block.append({"role": "user", "content": final_user})
                return block

            budget = self.settings.max_context_tokens
            messages = assemble()
            estimated = estimate_messages_tokens(
                messages, self.settings.chars_per_token
            )
            dropped_recent = 0
            dropped_recall = 0
            guard = 0

            while estimated >= budget and guard < 512:
                guard += 1
                if len(recent_block) > 2:
                    # Keep the latest exchange; older recent turns are already
                    # represented in the field/orbital memory.
                    recent_block.pop(0)
                    dropped_recent += 1
                elif recall:
                    recall.pop()
                    dropped_recall += 1
                elif recent_block:
                    recent_block.pop(0)
                    dropped_recent += 1
                elif gist_limit > 96:
                    gist_limit = 96
                elif len(self.wells) - len(hidden) > 1:
                    candidates = [
                        well for well in self.wells if well.well_id not in hidden
                    ]
                    victim = min(candidates, key=lambda well: well.mass)
                    hidden.add(victim.well_id)
                elif len(anchor_text) > 300:
                    anchor_text = _clip_middle(
                        anchor_text, max(300, int(len(anchor_text) * 0.6))
                    )
                elif len(user_text) > 200:
                    user_text = _clip_middle(
                        user_text, max(200, int(budget * self.settings.chars_per_token * 0.5))
                    )
                else:
                    # Last resort: keep only the anchor and the current question.
                    hidden.update(well.well_id for well in self.wells)
                    recent_block.clear()
                    anchor_text = _clip_middle(anchor_text, 120)
                    user_text = _clip_middle(user_text, 160)
                    messages = assemble()
                    estimated = estimate_messages_tokens(
                        messages, self.settings.chars_per_token
                    )
                    break
                messages = assemble()
                estimated = estimate_messages_tokens(
                    messages, self.settings.chars_per_token
                )

            cpt = self.settings.chars_per_token
            system_tokens = estimate_tokens(messages[0]["content"], cpt)
            zone3 = sum(
                estimate_messages_tokens([message], cpt)
                for message in messages[1 : 1 + len(recent_block)]
            )
            zone4 = (
                estimate_tokens(self._format_recall(recall), cpt) if recall else 0
            )
            current = estimate_tokens(user_text, cpt) + 4

            self.total_tokens_prompted += estimated
            self._persist_counters()

            stats: dict[str, Any] = {
                "estimated_prompt_tokens": estimated,
                "max_context_tokens": budget,
                "headroom_tokens": budget - estimated,
                "active_wells": len(self.wells),
                "rendered_wells": len(self.wells) - len(hidden),
                "well_masses": {
                    well.well_id: well.mass for well in self.wells
                },
                "orbital_hits": len(recall),
                "orbital_hit_turns": [int(hit["turn_idx"]) for hit in recall],
                "orbital_scores": [float(hit["score"]) for hit in recall],
                "recall_latency_ms": self.last_recall_ms,
                "recent_messages": len(self.recent),
                "dropped_recent_messages": dropped_recent,
                "dropped_recall_hits": dropped_recall,
                "hidden_wells": sorted(hidden),
                "gist_limit": gist_limit,
                "messages": len(messages),
                "zone_tokens": {
                    "zone12_anchor_field": system_tokens,
                    "zone3_recent": zone3,
                    "zone4_recall": zone4,
                    "current_query": current,
                },
                "prefix_chars": len(messages[0]["content"]),
                "embed_backend": self._embedder.backend,
            }
            return messages, stats

    # -------------------------------------------------------------- reporting
    def stats(self) -> dict[str, Any]:
        """Diagnostics for ``/sgf/stats`` and the CLI."""

        with self._lock:
            orbital_count = int(
                self._conn.execute("SELECT COUNT(*) FROM orbital_records").fetchone()[0]
            )
            transcript_count = int(
                self._conn.execute("SELECT COUNT(*) FROM transcript_log").fetchone()[0]
            )
            db_size = 0
            for suffix in ("", "-wal", "-shm"):
                path = Path(str(self.settings.db_path) + suffix)
                if path.exists():
                    db_size += path.stat().st_size
            return {
                "total_turns_ingested": self.total_turns,
                "total_messages_ingested": self.total_messages,
                "total_tokens_processed": self.total_tokens_ingested,
                "total_prompt_tokens_estimated": self.total_tokens_prompted,
                "recent_messages": len(self.recent),
                "recent_turns": self.settings.recent_turns,
                "active_wells": [
                    {
                        "well_id": well.well_id,
                        "mass": well.mass,
                        "gist": well.gist,
                        "last_updated_turn": well.last_updated_turn,
                    }
                    for well in self.wells
                ],
                "well_count": len(self.wells),
                "max_wells": self.settings.max_wells,
                "orbital_record_count": orbital_count,
                "orbital_matrix_bytes": orbital_count * EMBED_DIM * 4,
                "transcript_messages": transcript_count,
                "last_recall_latency_ms": self.last_recall_ms,
                "last_recall_hits": self.last_recall_hits,
                "db_path": str(self.settings.db_path),
                "db_size_bytes": db_size,
                "embed_backend": self._embedder.backend,
                "embed_model": self.settings.embed_model,
            }

    def close(self) -> None:
        executor = self._executor
        self._executor = None
        if executor is not None:
            executor.shutdown(wait=True, cancel_futures=True)
        with self._lock:
            try:
                self._persist_counters()
                self._conn.commit()
            finally:
                self._conn.close()

    def reset(self, *, archive: bool = True) -> str | None:
        """Archive (or delete) the database and start with fresh memory."""

        executor = self._executor
        self._executor = None
        if executor is not None:
            executor.shutdown(wait=True, cancel_futures=True)
        with self._lock:
            try:
                self._conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
            except sqlite3.Error:  # pragma: no cover - best effort
                pass
            self._conn.close()

            archived: Path | None = None
            db_path = self.settings.db_path
            if db_path.exists():
                if archive:
                    archive_dir = self.settings.data_dir / "archive"
                    archive_dir.mkdir(parents=True, exist_ok=True)
                    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                    archived = archive_dir / f"sgf_memory_{stamp}.db"
                    shutil.move(str(db_path), str(archived))
                else:
                    db_path.unlink()
                for suffix in ("-wal", "-shm"):
                    sidecar = Path(str(db_path) + suffix)
                    if sidecar.exists():
                        sidecar.unlink()

            self.recent = []
            self.wells = []
            self._ingested_hashes = set()
            self._orbital_hashes = set()
            self._orbital_buffer = None
            self._orbital_rows = []
            self._orbital_count = 0
            self._turn_idx = 0
            self.total_turns = 0
            self.total_messages = 0
            self.total_tokens_ingested = 0
            self.total_tokens_prompted = 0
            self.last_recall_ms = 0.0
            self.last_recall_hits = 0

            self._init_db()
            self._load_state()
            return str(archived) if archived else None

    # --------------------------------------------------------------- context
    def __enter__(self) -> "SemanticGravityMemory":
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()
