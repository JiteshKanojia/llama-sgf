"""Configuration for the local Semantic Gravity Fields (SGF) memory proxy.

All settings can be supplied through environment variables or a local ``.env``
file that sits next to the project root.  Environment variables always win over
``.env`` values.

The defaults reproduce the reference configuration from

    Curtis Siemens, "Fixed Memory, Long Context: Semantic Gravity Fields for
    Unmodified Language Models", arXiv:2612.17084 (Dec 2026).
    https://arxiv.org/abs/2612.17084

with a 4 096 token llama.cpp context and a 3 600 token soft prompt budget.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any, Mapping

__all__ = ["Settings", "load_dotenv"]


def load_dotenv(path: Path | str | None = None) -> dict[str, str]:
    """Parse a minimal ``.env`` file (``KEY=VALUE``, ``#`` comments, quotes).

    The parser is deliberately dependency-free and forgiving: malformed lines
    are skipped instead of aborting startup.
    """

    env_path = Path(path) if path is not None else Path.cwd() / ".env"
    values: dict[str, str] = {}
    if not env_path.is_file():
        return values

    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.lower().startswith("export "):
            line = line[7:].strip()
        key, sep, value = line.partition("=")
        if not sep:
            continue
        key = key.strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
            value = value[1:-1]
        else:
            value = value.split(" #", 1)[0].strip()
        if key:
            values[key] = value
    return values


def _first(env: Mapping[str, str], *names: str) -> str | None:
    for name in names:
        value = env.get(name)
        if value is not None and str(value).strip() != "":
            return str(value).strip()
    return None


def _as_int(value: str | None, default: int) -> int:
    if value is None:
        return default
    try:
        return int(value)
    except ValueError as exc:
        raise ValueError(f"expected an integer, got {value!r}") from exc


def _as_float(value: str | None, default: float) -> float:
    if value is None:
        return default
    try:
        return float(value)
    except ValueError as exc:
        raise ValueError(f"expected a number, got {value!r}") from exc


def _as_bool(value: str | None, default: bool) -> bool:
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on", "y"}


def _as_json_dict(value: str | None) -> dict[str, Any]:
    if not value:
        return {}
    try:
        parsed = json.loads(value)
    except json.JSONDecodeError as exc:
        raise ValueError(f"SGF_LLAMA_EXTRA_PAYLOAD is not valid JSON: {exc}") from exc
    if not isinstance(parsed, dict):
        raise ValueError("SGF_LLAMA_EXTRA_PAYLOAD must decode to a JSON object")
    return parsed


@dataclass(slots=True)
class Settings:
    """Runtime configuration for :class:`sgf_local.memory.SemanticGravityMemory`."""

    # --- llama.cpp endpoint -------------------------------------------------
    llama_server_url: str = "http://127.0.0.1:8080/v1/chat/completions"
    request_timeout: float = 300.0
    llama_extra_payload: dict[str, Any] = field(default_factory=dict)

    # --- embeddings (CPU only, never llama-server /v1/embeddings) -----------
    embed_model: str = "BAAI/bge-small-en-v1.5"
    embed_backend: str = "auto"  # auto | fastembed | hash

    # --- bounded memory model ----------------------------------------------
    max_wells: int = 24
    recent_turns: int = 4
    sim_threshold: float = 0.76
    orbital_top_k: int = 4
    orbital_min_sim: float = 0.48
    max_context_tokens: int = 3600
    chars_per_token: float = 4.0
    specificity_threshold: float = 0.30

    # --- storage ------------------------------------------------------------
    data_dir: Path = field(default_factory=lambda: Path("./sgf_data"))
    db_filename: str = "sgf_memory.db"

    # --- behaviour ----------------------------------------------------------
    zone2_refresh_on_merge: bool = False
    micro_summarizer: bool = False
    system_anchor: str = ""
    include_metadata: bool = True
    agent_passthrough: bool = True

    # --- proxy server -------------------------------------------------------
    proxy_host: str = "127.0.0.1"
    proxy_port: int = 8090

    def __post_init__(self) -> None:
        self.data_dir = Path(self.data_dir).expanduser()
        self.embed_backend = (self.embed_backend or "auto").strip().lower()
        if self.embed_backend not in {"auto", "fastembed", "hash"}:
            raise ValueError("embed_backend must be one of: auto, fastembed, hash")
        if not 1 <= self.max_wells <= 4096:
            raise ValueError("max_wells must be between 1 and 4096")
        if not 1 <= self.recent_turns <= 128:
            raise ValueError("recent_turns must be between 1 and 128")
        for name, value in (
            ("sim_threshold", self.sim_threshold),
            ("orbital_min_sim", self.orbital_min_sim),
            ("specificity_threshold", self.specificity_threshold),
        ):
            if not 0.0 <= float(value) <= 1.0:
                raise ValueError(f"{name} must be in [0, 1]")
        if self.max_context_tokens < 256:
            raise ValueError("max_context_tokens must be at least 256")
        if self.orbital_top_k < 1:
            raise ValueError("orbital_top_k must be >= 1")
        if self.chars_per_token <= 0:
            raise ValueError("chars_per_token must be positive")

    # ------------------------------------------------------------------ paths
    @property
    def db_path(self) -> Path:
        return self.data_dir / self.db_filename

    def prepare(self) -> "Settings":
        """Create the data directory and return ``self`` for chaining."""

        self.data_dir.mkdir(parents=True, exist_ok=True)
        return self

    # ------------------------------------------------------------------ env
    @classmethod
    def from_env(
        cls,
        env: Mapping[str, str] | None = None,
        *,
        dotenv_path: Path | str | None = None,
    ) -> "Settings":
        """Build settings from ``.env`` plus environment variables."""

        merged: dict[str, str] = load_dotenv(dotenv_path)
        merged.update({k: v for k, v in (env or os.environ).items() if v is not None})

        get = lambda *names: _first(merged, *names)  # noqa: E731

        defaults = cls()
        return cls(
            llama_server_url=get("LLAMA_SERVER_URL", "SGF_LLAMA_SERVER_URL")
            or defaults.llama_server_url,
            request_timeout=_as_float(
                get("SGF_REQUEST_TIMEOUT", "REQUEST_TIMEOUT"), defaults.request_timeout
            ),
            llama_extra_payload=_as_json_dict(get("SGF_LLAMA_EXTRA_PAYLOAD")),
            embed_model=get("EMBED_MODEL", "SGF_EMBED_MODEL") or defaults.embed_model,
            embed_backend=get("SGF_EMBED_BACKEND", "EMBED_BACKEND")
            or defaults.embed_backend,
            max_wells=_as_int(get("MAX_WELLS", "SGF_MAX_WELLS"), defaults.max_wells),
            recent_turns=_as_int(
                get("RECENT_TURNS", "SGF_RECENT_TURNS"), defaults.recent_turns
            ),
            sim_threshold=_as_float(
                get("SIM_THRESHOLD", "SGF_SIM_THRESHOLD"), defaults.sim_threshold
            ),
            orbital_top_k=_as_int(
                get("ORBITAL_TOP_K", "SGF_ORBITAL_TOP_K"), defaults.orbital_top_k
            ),
            orbital_min_sim=_as_float(
                get("ORBITAL_MIN_SIM", "SGF_ORBITAL_MIN_SIM"), defaults.orbital_min_sim
            ),
            max_context_tokens=_as_int(
                get("MAX_CONTEXT_TOKENS", "SGF_MAX_CONTEXT_TOKENS"),
                defaults.max_context_tokens,
            ),
            chars_per_token=_as_float(
                get("SGF_CHARS_PER_TOKEN"), defaults.chars_per_token
            ),
            specificity_threshold=_as_float(
                get("SGF_SPECIFICITY_THRESHOLD"), defaults.specificity_threshold
            ),
            data_dir=Path(get("DATA_DIR", "SGF_DATA_DIR") or str(defaults.data_dir)),
            db_filename=get("SGF_DB_FILENAME") or defaults.db_filename,
            zone2_refresh_on_merge=_as_bool(
                get("SGF_ZONE2_REFRESH_ON_MERGE"), defaults.zone2_refresh_on_merge
            ),
            micro_summarizer=_as_bool(
                get("SGF_MICRO_SUMMARIZER"), defaults.micro_summarizer
            ),
            system_anchor=get("SGF_SYSTEM_ANCHOR") or defaults.system_anchor,
            include_metadata=_as_bool(
                get("SGF_INCLUDE_METADATA"), defaults.include_metadata
            ),
            agent_passthrough=_as_bool(
                get("SGF_AGENT_PASSTHROUGH"), defaults.agent_passthrough
            ),
            proxy_host=get("SGF_PROXY_HOST") or defaults.proxy_host,
            proxy_port=_as_int(get("SGF_PROXY_PORT"), defaults.proxy_port),
        )

    def as_dict(self) -> dict[str, Any]:
        """JSON-friendly snapshot used by diagnostics endpoints."""

        result: dict[str, Any] = {}
        for item in fields(self):
            value = getattr(self, item.name)
            result[item.name] = str(value) if isinstance(value, Path) else value
        result["db_path"] = str(self.db_path)
        return result
