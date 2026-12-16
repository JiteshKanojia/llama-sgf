"""Local Semantic Gravity Fields (SGF) memory proxy for ``llama.cpp``.

The package reproduces the bounded memory contract of

    Curtis Siemens, "Fixed Memory, Long Context: Semantic Gravity Fields for
    Unmodified Language Models", arXiv:2612.17084 (Dec 2026).
    https://arxiv.org/abs/2612.17084

at the context-orchestration layer: a fixed-size semantic gravity field, a
short verbatim window, and disk-backed orbital recall, all compiled into a
prefix-cache-friendly prompt for an unmodified ``llama-server``.
"""

from __future__ import annotations

from .config import Settings
from .memory import (
    DEFAULT_SYSTEM_ANCHOR,
    EMBED_DIM,
    GIST_LIMIT,
    GravityWell,
    SemanticGravityMemory,
    estimate_messages_tokens,
    estimate_tokens,
)

__version__ = "1.0.0"

__all__ = [
    "DEFAULT_SYSTEM_ANCHOR",
    "EMBED_DIM",
    "GIST_LIMIT",
    "GravityWell",
    "SemanticGravityMemory",
    "Settings",
    "estimate_messages_tokens",
    "estimate_tokens",
    "__version__",
]
