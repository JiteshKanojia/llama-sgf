"""Tests for the local Semantic Gravity Fields memory proxy.

Reference: https://arxiv.org/abs/2612.17084
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import requests

from sgf_local.config import Settings, load_dotenv
from sgf_local.memory import (
    EMBED_DIM,
    GIST_LIMIT,
    HashEmbedder,
    SemanticGravityMemory,
    estimate_messages_tokens,
)

WORDS = (
    "alpha bravo charlie delta echo foxtrot golf hotel india juliet kilo lima "
    "mike november oscar papa quebec romeo sierra tango uniform victor whiskey "
    "xray yankee zulu amber basalt cobalt dahlia ember fjord garnet hazel iris "
    "jasper kelp lilac marble nimbus onyx pearl quartz raven saffron topaz umber "
    "vellum willow xenon yarrow zephyr acorn birch cedar dogwood elm fir ginkgo "
    "hickory ivy juniper koa larch maple nutmeg olive pecan quince rowan spruce "
    "teak walnut yew zinc argon boron carbon deuterium helium iodine krypton "
    "lithium magnesium neon oxygen potassium radon silicon titanium uranium "
    "vanadium tungsten yttrium zircon"
).split()

DISTRACTORS = (
    "I baked a sourdough loaf with a long cold ferment and the crust finally opened.",
    "The telescope showed Saturn's rings clearly despite the hazy autumn sky.",
    "My tomato seedlings need staking before the first frost arrives this weekend.",
    "The jazz trio rehearsed a slower arrangement of the standard in the small hall.",
    "I cycled the coastal route and climbed the long hill into the headwind.",
    "She mixed burnt umber with a little linseed oil to glaze the canvas.",
    "The night train to the mountains leaves from platform six after midnight.",
    "He sacrificed a knight to open the diagonal and the endgame turned quickly.",
    "The kiln reached temperature slowly, so the glaze did not craze at all.",
    "A heron stood motionless at the reed bed while the light faded."
)


# ---------------------------------------------------------------------------
# fixtures / helpers
# ---------------------------------------------------------------------------
@pytest.fixture()
def memory_factory(tmp_path: Path):
    created: list[SemanticGravityMemory] = []

    def factory(**overrides: object) -> SemanticGravityMemory:
        defaults: dict[str, object] = {
            "embed_backend": "hash",
            "data_dir": tmp_path / f"memory_{len(created)}",
        }
        defaults.update(overrides)
        summarizer = defaults.pop("summarizer", None)
        mem = SemanticGravityMemory(
            Settings(**defaults),  # type: ignore[arg-type]
            summarizer=summarizer,  # type: ignore[arg-type]
        )
        created.append(mem)
        return mem

    yield factory
    for mem in created:
        mem.close()


def synthetic_text(index: int, words: int, salt: str) -> str:
    """Deterministic, lexically distinct filler with roughly ``words`` words."""

    rng = np.random.RandomState(1000 + index)
    picks = rng.choice(len(WORDS), size=words, replace=True)
    return f"{salt} session {index}: " + " ".join(WORDS[int(i)] for i in picks) + "."


def zone_prefix(messages: list[dict[str, str]]) -> str:
    """Serialized Zone 1 + Zone 2 prefix (one system message) to be cached."""

    return messages[0]["content"]


# ---------------------------------------------------------------------------
# 1. bounded memory invariant
# ---------------------------------------------------------------------------
def test_bounded_memory_invariant(memory_factory) -> None:
    mem = memory_factory(max_context_tokens=3600)
    for index in range(150):
        mem.ingest_turn("user", synthetic_text(index, 85, "We reviewed the plan"))
        mem.ingest_turn("assistant", synthetic_text(index + 400, 70, "My analysis"))

    messages, stats = mem.build_messages(
        "Summarise the whole conversation, including any exact values and paths."
    )

    assert len(mem.wells) <= mem.settings.max_wells
    assert len(mem.recent) <= mem.settings.recent_turns * 2
    assert stats["estimated_prompt_tokens"] < mem.settings.max_context_tokens
    assert stats["estimated_prompt_tokens"] == estimate_messages_tokens(
        messages, mem.settings.chars_per_token
    )
    assert mem.total_tokens_ingested > 35_000  # ~40k token synthetic history
    assert messages[0]["role"] == "system"
    assert all(message["role"] in ("user", "assistant") for message in messages[1:])
    assert messages[-1]["role"] == "user"
    assert mem.stats()["orbital_record_count"] > 150


# ---------------------------------------------------------------------------
# 2. gravitational merging
# ---------------------------------------------------------------------------
def test_gravitational_merging(memory_factory) -> None:
    mem = memory_factory()
    turn_text = (
        "We keep debugging the Kafka consumer lag on staging; the broker drops "
        "partitions and the rebalance never settles."
    )
    for index in range(10):
        mem.ingest_turn("user", f"{turn_text} Attempt {index} reproduced it.")
    mem.flush_recent()

    assert len(mem.wells) == 1, [well.gist for well in mem.wells]
    assert mem.wells[0].mass == 10
    assert mem.wells[0].well_id == 1
    centroid = mem.wells[0].centroid
    assert centroid.shape == (EMBED_DIM,)
    assert np.isclose(float(np.linalg.norm(centroid)), 1.0, atol=1e-5)
    assert len(mem.wells[0].gist) <= GIST_LIMIT


# ---------------------------------------------------------------------------
# 3. needle-in-a-haystack orbital recall
# ---------------------------------------------------------------------------
def test_needle_in_haystack_orbital_recall(memory_factory) -> None:
    mem = memory_factory()
    needle = "The staging Kafka broker listens on port 9094 with SASL_SSL"

    mem.ingest_turn("user", "We are mapping the data platform components today.")
    mem.ingest_turn("assistant", "Understood, I will keep the inventory.")
    mem.ingest_turn("user", needle)
    mem.ingest_turn("assistant", "Noted: staging Kafka uses port 9094 over SASL_SSL.")

    for index in range(80):
        mem.ingest_turn(
            "user", f"{DISTRACTORS[index % len(DISTRACTORS)]} Note {index}."
        )
        mem.ingest_turn(
            "assistant", synthetic_text(index + 900, 40, "That is a fair point")
        )

    assert len(mem.recent) <= mem.settings.recent_turns * 2
    hits = mem.orbital_recall("Which port does staging Kafka use?")

    assert hits, "orbital recall returned nothing"
    assert all(hit["score"] >= mem.settings.orbital_min_sim for hit in hits)
    assert len(hits) <= mem.settings.orbital_top_k
    assert hits[0]["turn_idx"] == 2
    assert any(
        hit["text"] == needle and hit["turn_idx"] == 2 for hit in hits
    ), [hit["text"] for hit in hits]
    assert mem.last_recall_ms >= 0.0


# ---------------------------------------------------------------------------
# 4. prefix-cache stability
# ---------------------------------------------------------------------------
def test_prefix_cache_stability(memory_factory) -> None:
    mem = memory_factory()
    base = (
        "We are tuning the Kafka consumer retry backoff in staging; the broker "
        "keeps dropping partitions."
    )
    for index in range(20):
        mem.ingest_turn(
            "user", f"{base} Attempt {index} confirmed the same behaviour."
        )
    mem.flush_recent()
    assert len(mem.wells) == 1

    first_messages, _ = mem.build_messages("What did we decide about Kafka retries?")
    first_prefix = zone_prefix(first_messages)
    masses_before = [well.mass for well in mem.wells]

    # Ten further exchanges: eight stay in Zone 3, the rest merge into the well.
    for index in range(20, 30):
        mem.ingest_turn(
            "user", f"{base} Attempt {index} confirmed the same behaviour."
        )
        mem.ingest_turn(
            "assistant", f"{base} Attempt {index} acknowledged, keeping the same retry."
        )

    second_messages, second_stats = mem.build_messages("And now?")
    assert zone_prefix(second_messages) == first_prefix
    assert len(mem.wells) == 1
    assert [well.mass for well in mem.wells][0] > masses_before[0]
    assert second_stats["estimated_prompt_tokens"] < mem.settings.max_context_tokens
    # The recent window is allowed to change; only the cached prefix must not.
    assert second_stats["recent_messages"] <= mem.settings.recent_turns * 2


# ---------------------------------------------------------------------------
# supporting behaviour
# ---------------------------------------------------------------------------
def test_specificity_detector(memory_factory) -> None:
    mem = memory_factory()
    specific = (
        "Deploy v2.14.3 to /srv/app/config at 10.0.0.42:8443 using API_KEY "
        "SASL_SSL and remember the exact token."
    )
    prose = "We talked for a while about how the project felt and what to try next."

    assert mem.compute_specificity(specific) >= mem.settings.specificity_threshold
    assert mem.compute_specificity(prose) < mem.settings.specificity_threshold
    assert 0.0 <= mem.compute_specificity(specific) <= 1.0
    assert 0.0 <= mem.compute_specificity("") <= 1.0


def test_high_specificity_message_is_archived_immediately(memory_factory) -> None:
    mem = memory_factory()
    fact = "The production Redis endpoint is redis://cache.internal:6380/0"
    mem.ingest_turn("user", fact)

    # Archived on ingestion even though it is still inside the literal window...
    assert mem.stats()["orbital_record_count"] == 1

    # ...and therefore recall is suppressed until it leaves Zone 3.
    mem.flush_recent()
    hits = mem.orbital_recall("What is the production Redis endpoint?")
    assert any(hit["text"] == fact for hit in hits)


def test_recall_dedupes_literal_recent_window(memory_factory) -> None:
    mem = memory_factory()
    fact = "The staging Kafka broker listens on port 9094 with SASL_SSL"
    mem.ingest_turn("user", fact)
    assert fact in [message["content"] for message in mem.recent]

    hits = mem.orbital_recall("Which port does staging Kafka use?")
    assert all(hit["text"] != fact for hit in hits)

    mem.flush_recent()
    hits = mem.orbital_recall("Which port does staging Kafka use?")
    assert any(hit["text"] == fact for hit in hits)


def test_recall_block_sits_immediately_before_user_message(memory_factory) -> None:
    mem = memory_factory()
    fact = "The staging Kafka broker listens on port 9094 with SASL_SSL"
    mem.ingest_turn("user", fact)
    mem.flush_recent()

    messages, stats = mem.build_messages("Which port does staging Kafka use?")

    assert stats["orbital_hits"] >= 1
    assert messages[-1]["role"] == "user"
    assert messages[-1]["content"].endswith("Which port does staging Kafka use?")
    assert "Orbital Recall" in messages[-1]["content"]
    assert "9094" in messages[-1]["content"]
    # Chat templates such as Nanbeige's reject non-leading system messages.
    assert messages[0]["role"] == "system"
    assert sum(message["role"] == "system" for message in messages) == 1



def test_orbital_cache_updates_after_load(memory_factory) -> None:
    mem = memory_factory()
    mem.ingest_turn("user", "The staging Kafka broker listens on port 9094.")
    mem.flush_recent()
    assert mem.orbital_recall("staging kafka broker port")

    mem.ingest_turn("user", "The production Redis endpoint is cache.internal:6380.")
    mem.flush_recent()
    hits = mem.orbital_recall("production redis endpoint at cache.internal")
    assert any("6380" in hit["text"] for hit in hits)


def test_single_huge_recent_message_is_trimmed(memory_factory) -> None:
    mem = memory_factory(max_context_tokens=800)
    mem.ingest_turn("user", synthetic_text(7, 20_000, "Filler"))
    messages, stats = mem.build_messages("What now?")

    assert stats["estimated_prompt_tokens"] < 800
    assert stats["dropped_recent_messages"] == 1
    assert messages[-1] == {"role": "user", "content": "What now?"}


def test_recall_survives_recent_window_trimming(memory_factory) -> None:
    mem = memory_factory(max_context_tokens=2600)
    fact = "The staging Kafka broker listens on port 9094 with SASL_SSL"
    mem.ingest_turn("user", fact)
    mem.flush_recent()
    for index in range(4):
        mem.ingest_turn("user", synthetic_text(index, 230, "We reviewed the plan"))
        mem.ingest_turn(
            "assistant", synthetic_text(index + 100, 230, "My notes")
        )

    messages, stats = mem.build_messages("Which port does staging Kafka use?")

    assert stats["dropped_recent_messages"] > 0
    assert stats["orbital_hits"] >= 1
    assert "Orbital Recall" in messages[-1]["content"]
    assert stats["estimated_prompt_tokens"] < 2600


def test_huge_query_stays_within_budget(memory_factory) -> None:
    mem = memory_factory(max_context_tokens=1200)
    for index in range(12):
        mem.ingest_turn("user", synthetic_text(index, 60, "We reviewed the plan"))
    huge = "Please reconcile the following details. " + synthetic_text(999, 3000, "Data")
    messages, stats = mem.build_messages(huge)
    assert stats["estimated_prompt_tokens"] < 1200
    assert messages[-1]["role"] == "user"


def test_reset_archives_and_clears(memory_factory, tmp_path: Path) -> None:
    mem = memory_factory()
    mem.ingest_turn("user", "The staging Kafka broker listens on port 9094.")
    mem.flush_recent()
    assert mem.wells

    archived = mem.reset(archive=True)

    assert archived is not None
    assert Path(archived).is_file()
    assert mem.wells == []
    assert mem.recent == []
    assert mem.stats()["orbital_record_count"] == 0


def test_stats_report_memory_footprint(memory_factory) -> None:
    mem = memory_factory()
    mem.ingest_turn("user", "The staging Kafka broker listens on port 9094.")
    mem.flush_recent()
    stats = mem.stats()
    for key in (
        "total_turns_ingested",
        "total_tokens_processed",
        "active_wells",
        "orbital_record_count",
        "last_recall_latency_ms",
        "db_size_bytes",
        "embed_backend",
    ):
        assert key in stats
    assert stats["total_turns_ingested"] == 1
    assert stats["active_wells"][0]["mass"] == 1
    assert stats["orbital_record_count"] == 1


def test_optional_background_micro_summarizer(memory_factory) -> None:
    seen: list[str] = []

    def summarizer(old_gist: str, new_text: str) -> str:
        seen.append(new_text)
        return f"consolidated: {new_text[:60]}"

    mem = memory_factory(micro_summarizer=True, summarizer=summarizer)
    base = "The staging Kafka consumer keeps lagging during the nightly rebalance."
    for index in range(10):
        mem.ingest_turn("user", f"{base} Attempt {index} reproduced it.")
    mem.flush_recent()

    assert mem.wait_for_background(timeout=10.0)
    assert seen
    assert all(well.gist.startswith("consolidated:") for well in mem.wells)


def test_hash_embedder_is_deterministic_and_normalised() -> None:
    embedder = HashEmbedder()
    first = embedder.embed_one("staging kafka broker port 9094")
    second = embedder.embed_one("staging kafka broker port 9094")
    other = embedder.embed_one("sourdough bread and autumn gardening")
    assert first.shape == (EMBED_DIM,)
    assert np.allclose(first, second)
    assert np.isclose(float(np.linalg.norm(first)), 1.0, atol=1e-5)
    assert float(first @ other) < 0.2


def test_settings_from_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("MAX_WELLS", "12")
    monkeypatch.setenv("RECENT_TURNS", "2")
    monkeypatch.setenv("SIM_THRESHOLD", "0.5")
    monkeypatch.setenv("MAX_CONTEXT_TOKENS", "2048")
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "env_data"))
    monkeypatch.setenv("SGF_EMBED_BACKEND", "hash")
    monkeypatch.setenv("SGF_ZONE2_REFRESH_ON_MERGE", "true")

    settings = Settings.from_env(env={})

    assert settings.max_wells == 12
    assert settings.recent_turns == 2
    assert settings.sim_threshold == 0.5
    assert settings.max_context_tokens == 2048
    assert settings.data_dir == tmp_path / "env_data"
    assert settings.embed_backend == "hash"
    assert settings.zone2_refresh_on_merge is True


def test_dotenv_parsing(tmp_path: Path) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(
        "# comment\nMAX_WELLS=8\nexport SIM_THRESHOLD='0.6'\nDATA_DIR=./somewhere\n",
        encoding="utf-8",
    )
    values = load_dotenv(env_file)
    assert values == {
        "MAX_WELLS": "8",
        "SIM_THRESHOLD": "0.6",
        "DATA_DIR": "./somewhere",
    }


def test_absorb_history_is_idempotent(memory_factory) -> None:
    mem = memory_factory()
    history = [
        {"role": "user", "content": "We should pin the Kafka client to 3.7.1."},
        {"role": "assistant", "content": "Pinned version 3.7.1 noted."},
    ]
    assert mem.absorb_history(history) == 2
    assert mem.absorb_history(history) == 0
    assert mem.total_messages == 2


# ---------------------------------------------------------------------------
# real CPU embedding backend (skipped when the model is unavailable offline)
# ---------------------------------------------------------------------------
def test_fastembed_backend_smoke(tmp_path: Path) -> None:
    pytest.importorskip("fastembed")
    try:
        mem = SemanticGravityMemory(
            Settings(embed_backend="fastembed", data_dir=tmp_path / "fastembed")
        )
    except Exception as exc:  # pragma: no cover - offline environment
        pytest.skip(f"fastembed model unavailable: {exc}")
    try:
        query = mem.embed("Which port does staging Kafka use?")
        fact = mem.embed("The staging Kafka broker listens on port 9094 with SASL_SSL")
        other = mem.embed("I baked sourdough bread and pruned the tomato seedlings.")
        assert query.shape == (EMBED_DIM,)
        assert float(query @ fact) > float(query @ other)
        assert float(query @ fact) >= Settings().orbital_min_sim
    finally:
        mem.close()

# ---------------------------------------------------------------------------
# OpenAI-compatible proxy (TestClient needs httpx; skipped if unavailable)
# ---------------------------------------------------------------------------
class FakeLlamaResponse:
    def __init__(
        self,
        payload: dict | None = None,
        lines: list[str] | None = None,
        status_code: int = 200,
    ) -> None:
        self.payload = payload or {}
        self.lines = lines or []
        self.status_code = status_code
        self.text = ""

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise requests.HTTPError(f"status {self.status_code}")

    def json(self) -> dict:
        return self.payload

    def __enter__(self) -> "FakeLlamaResponse":
        return self

    def __exit__(self, *exc_info: object) -> bool:
        return False

    def iter_lines(self, decode_unicode: bool = False):
        yield from self.lines


def _proxy_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, response_factory):
    server = pytest.importorskip("sgf_local.server")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    settings = Settings(embed_backend="hash", data_dir=tmp_path / "proxy")
    mem = SemanticGravityMemory(settings)
    calls: list[dict] = []

    def fake_post(url: str, **kwargs: object) -> FakeLlamaResponse:
        calls.append({"url": url, **kwargs})
        return response_factory()

    monkeypatch.setattr(server.requests, "post", fake_post)
    client = TestClient(server.create_app(settings, mem))
    return client, mem, calls


def test_proxy_non_streaming_and_ingestion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    payload = {
        "choices": [
            {"index": 0, "message": {"role": "assistant", "content": "Hello from llama"}}
        ],
        "timings": {"prompt_per_second": 600.0, "predicted_per_second": 50.0},
    }
    client, mem, calls = _proxy_client(
        tmp_path, monkeypatch, lambda: FakeLlamaResponse(payload=payload)
    )
    fact = "The staging Kafka broker listens on port 9094 with SASL_SSL"

    response = client.post(
        "/v1/chat/completions",
        json={"messages": [{"role": "user", "content": fact}]},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["choices"][0]["message"]["content"] == "Hello from llama"
    assert body["sgf"]["estimated_prompt_tokens"] < 3600
    forwarded = calls[0]["json"]["messages"]
    assert [message["role"] for message in forwarded] == ["system", "user"]
    assert forwarded[-1]["content"] == fact
    assert mem.total_turns == 1
    assert mem.total_messages == 2
    assert mem.stats()["orbital_record_count"] == 1

    # A frontend that re-sends its own history must not double-ingest it.
    second = client.post(
        "/v1/chat/completions",
        json={
            "messages": [
                {"role": "user", "content": fact},
                {"role": "assistant", "content": "Hello from llama"},
                {"role": "user", "content": "What should I check next?"},
            ]
        },
    )
    assert second.status_code == 200
    assert mem.total_turns == 2
    assert mem.total_messages == 4
    mem.close()


def test_proxy_streaming_passthrough(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    lines = [
        'data: {"choices": [{"index": 0, "delta": {"content": "Hello "}}]}',
        "",
        'data: {"choices": [{"index": 0, "delta": {"content": "stream"}}]}',
        "",
        "data: [DONE]",
        "",
    ]
    client, mem, calls = _proxy_client(
        tmp_path, monkeypatch, lambda: FakeLlamaResponse(lines=lines)
    )

    response = client.post(
        "/v1/chat/completions",
        json={"messages": [{"role": "user", "content": "Hi"}], "stream": True},
    )

    assert response.status_code == 200
    assert "text/event-stream" in response.headers["content-type"]
    assert "Hello " in response.text
    assert "data: [DONE]" in response.text
    assert calls[0]["json"]["stream"] is True
    assert any(
        message["role"] == "assistant" and message["content"] == "Hello stream"
        for message in mem.recent
    )
    mem.close()


def test_proxy_forwards_agent_tool_chain(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    payload = {
        "choices": [
            {"index": 0, "message": {"role": "assistant", "content": "done"}}
        ]
    }
    client, mem, calls = _proxy_client(
        tmp_path, monkeypatch, lambda: FakeLlamaResponse(payload=payload)
    )
    tools = [
        {
            "type": "function",
            "function": {
                "name": "read_file",
                "description": "Read a file",
                "parameters": {
                    "type": "object",
                    "properties": {"path": {"type": "string"}},
                    "required": ["path"],
                },
            },
        }
    ]

    response = client.post(
        "/v1/chat/completions",
        json={
            "model": "local",
            "messages": [
                {"role": "system", "content": "You are a coding agent."},
                {"role": "user", "content": "Read foo.py"},
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {
                                "name": "read_file",
                                "arguments": '{"path":"foo.py"}',
                            },
                        }
                    ],
                },
                {
                    "role": "tool",
                    "tool_call_id": "call_1",
                    "content": "print('hi')",
                },
                {"role": "user", "content": "Now explain foo.py."},
            ],
            "tools": tools,
            "tool_choice": "auto",
        },
    )

    assert response.status_code == 200
    assert response.json()["sgf"]["agent_mode"] is True
    forwarded = calls[0]["json"]
    assert [m["role"] for m in forwarded["messages"]] == [
        "system",
        "user",
        "assistant",
        "tool",
        "user",
    ]
    assert forwarded["messages"][2]["tool_calls"][0]["function"]["name"] == "read_file"
    assert forwarded["messages"][3]["tool_call_id"] == "call_1"
    assert forwarded["messages"][3]["content"] == "print('hi')"
    assert forwarded["tools"][0]["function"]["name"] == "read_file"
    assert forwarded["tool_choice"] == "auto"
    assert mem.total_messages >= 2
    mem.close()


def test_proxy_reports_upstream_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    server = pytest.importorskip("sgf_local.server")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    settings = Settings(embed_backend="hash", data_dir=tmp_path / "proxy_error")
    mem = SemanticGravityMemory(settings)

    def boom(*args: object, **kwargs: object) -> None:
        raise requests.ConnectionError("llama-server is down")

    monkeypatch.setattr(server.requests, "post", boom)
    client = TestClient(server.create_app(settings, mem))

    response = client.post(
        "/v1/chat/completions",
        json={"messages": [{"role": "user", "content": "hello"}]},
    )
    assert response.status_code == 502
    mem.close()
