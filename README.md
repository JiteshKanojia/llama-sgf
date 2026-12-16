# llama-sgf — fixed memory, long context for `llama.cpp`

> GitHub repo: **[llama-sgf](https://github.com/JiteshKanojia/llama-sgf)** · Python package: `sgf_local` · model id: `sgf-local`

A local-first Python proxy and chat client that gives **any unmodified GGUF model
served by `llama-server`** a long-term memory measured in millions of tokens while
the model keeps a **fixed 4096-token context**. Resident KV cache stays constant
(≈12–25 MB with `q8_0` KV); old turns are compressed into a fixed-size
**Semantic Gravity Field** and exact details are restored on demand from a
disk-backed **orbital memory**.

Reference implementation of the context-orchestration layer of:

> Curtis Siemens, *Fixed Memory, Long Context: Semantic Gravity Fields for
> Unmodified Language Models*, arXiv:2612.17084, December 2026.
> <https://arxiv.org/abs/2612.17084>

No changes to `llama.cpp`, no cloud calls, no fine-tuning, no `/v1/embeddings`
requests against the GPU server. Embeddings run on the CPU with `fastembed`
(`BAAI/bge-small-en-v1.5`, 384 dims, ~45 MB RAM).

---

## Contents

```
sgf_local/
├── sgf_local/
│   ├── config.py     # env/.env settings (dataclass)
│   ├── memory.py     # SemanticGravityMemory: zones, wells, orbital recall
│   ├── server.py     # OpenAI-compatible proxy on :8090
│   └── cli.py        # interactive chat client
├── scripts/
│   ├── start_llama.sh
│   ├── start_sgf.sh
│   ├── start_llama.ps1
│   ├── start_sgf.ps1
│   ├── run.ps1
│   ├── serve.ps1
│   ├── pi-sgf.ps1
│   ├── stop.ps1
│   └── download_model.ps1
├── tests/
│   └── test_sgf.py   # 24 unit/integration tests
├── benchmarks/
│   ├── benchmark_sgf.py   # 8K→4M needle benchmark
│   ├── make_visuals.py    # charts + animations
│   ├── make_thread.py     # X thread from results
│   ├── validate_results.py
│   ├── README.md
│   └── results/
├── requirements.txt
├── pytest.ini
├── .env.example
├── LICENSE
├── NOTICE
└── README.md
```

---

## How it works

Four zones are compiled into every prompt, ordered **most static → most dynamic**
so `llama-server` can reuse the leading prompt bytes from its prefix cache:

```
┌────────────────────────────── prompt (≤ 3 600 est. tokens) ──────────────────────────────┐
│ Zone 1+2  System anchor +    pinned instructions and ≤ 24 wells, well_id ascending:      │
│           Semantic Gravity   [W003 | mass 7] gist…  (one system message)                 │
│ Zone 3    Literal recent     last 4 user/assistant exchanges verbatim                    │
│ Zone 4    Orbital Recall     top-4 verbatim excerpts, sim ≥ 0.48, prepended to the       │
│           + current query    current user message                                        │
└──────────────────────────────────────────────────────────────────────────────────────────┘
   └──────────────── stable cached prefix ─────────────────┘  └── volatile tail ──┘
```

### Zone 1 — System anchor

A fixed instruction block explaining how to read the gravity field and orbital
recall. It never contains timestamps or counters, so it is byte-identical across
turns. A caller-supplied system prompt is used as the anchor body and the fixed
SGF protocol text is appended. Zone 1 and Zone 2 are emitted as a **single**
system message: strict chat templates (including Nanbeige's) reject any system
message that is not the first one.

### Zone 2 — Semantic Gravity Field (≤ 24 wells)

Each well is stored in SQLite and cached in RAM:

| field | meaning |
|---|---|
| `well_id` | monotonic id, never renumbered |
| `centroid` | normalised `float32[384]` |
| `mass` | number of merged turns |
| `gist` | bounded summary, ≤ 220 chars |
| `last_updated_turn` | turn index of the latest merge |

When a message spills out of Zone 3:

* embed it and compare against every active centroid;
* if `max(cos) ≥ SIM_THRESHOLD` (0.76), update
  `c ← normalize(m·c + v)`, `m ← m + 1`, and append a compact delta to the gist;
* otherwise create a new well; if the field is full, evict the well with the
  lowest `(mass, last_updated_turn)`.

Wells are serialised by `well_id` ascending — **not** by mass or recency — so
adding a merge never reorders existing wells. The prompt-visible `mass`/`gist`
is a snapshot refreshed only when the well *set* changes (new well or eviction).
That is what keeps Zone 2 byte-stable while a topic keeps growing; set
`SGF_ZONE2_REFRESH_ON_MERGE=1` if you prefer fresher gists and less cache reuse.

### Zone 3 — Literal recent window

The last `RECENT_TURNS` (4) exchanges are kept verbatim. Messages older than
`RECENT_TURNS * 2` are popped from the front and routed into Zone 2 and Zone 4.

### Zone 4 — Orbital memory and recall

* **Write path:** every evicted message is archived verbatim, and any incoming
  message with a high specificity score (numbers ≥ 3 digits, decimals, ports,
  IPs, versions, paths, URLs, UUIDs, `ALL_CAPS`, snake_case identifiers,
  constraint keywords) is archived immediately.
* **Read path:** on each new user query, the query is embedded on the CPU, all
  orbital vectors are multiplied in one `(N, 384) @ (384,)` matmul, and the top
  `ORBITAL_TOP_K = 4` records scoring ≥ 0.48 are returned, deduplicated against
  the literal recent window and each other.
* **Injection position:** the recall block is prepended to the current user
  message, immediately above the query text. The prefix (Zones 1–3) stays
  contiguous and cacheable, and the prompt keeps a single leading system message
  for strict chat templates.

### Storage

```
sgf_data/sgf_memory.db     (SQLite, WAL mode)
├── transcript_log   every message, role, turn, token estimate, hash
├── orbital_records  verbatim text + float32[384] embedding BLOB + specificity
├── gravity_wells    centroid BLOB, mass, gist, last_updated_turn
└── meta             counters and the well-id sequence
```

Embeddings are raw `numpy.float32.tobytes()` blobs read back with
`np.frombuffer`; the search matrix is cached in RAM and invalidated on write.
`/reset` checkpoints the WAL, moves the DB to `sgf_data/archive/`, and starts a
fresh one.

---

## How this relates to the paper

The paper replaces the transformer's KV cache with a fixed-size semantic field
and an orbital store on disk, evaluated on an unmodified Gemma 4 E2B. This
project implements the same **memory contract** one level up, because a stock
`llama-server` offers no KV-cache plugin API.

| Paper (tensor level) | This proxy (context level) |
|---|---|
| Fixed-size SGF state (~19 MB at 4K–4M tokens) | Fixed token budget (≤ 3 600 tokens): anchor + ≤ 24 wells + 4 recent turns |
| KV cache replaced by a learned/constructed field | KV cache never grows: `llama-server` is pinned to `-c 4096` |
| Orbital memory on disk, recall into context | SQLite + float32 blobs, top-k cosine recall injected before the query |
| Gist/centroid merging of history | Mass-weighted centroid merge + bounded extractive gist |
| Exact details restored verbatim | Verbatim orbital records, deduplicated against Zone 3 |

Resident GPU memory stays flat because the prompt and KV cache are bounded; the
orbital archive grows on disk only. The in-RAM search matrix costs ~1.5 KB per
archived record (≈150 MB at 100k records); the paper's field is smaller, but the
GPU footprint — the scarce resource on a 4 GB card — is identical in behaviour.

---

## Quick start

### 1. Install

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
cp .env.example .env               # optional; all values have defaults
```

`fastembed` downloads `BAAI/bge-small-en-v1.5` once (~45 MB) on first use. If it
is unavailable, the engine falls back to deterministic hash embeddings
(`SGF_EMBED_BACKEND=auto`); force either backend with `fastembed` or `hash`.

### 2. Start `llama-server` (4 GB VRAM profile)

```bash
./scripts/start_llama.sh
# (on Windows or without the executable bit: bash scripts/start_llama.sh)
# or manually:
llama-server \
  -m ./models/gemma-4-E2B-it-Q4_K_M.gguf \
  -c 4096 \
  -ngl 99 \
  -fa on \
  -ctk q8_0 -ctv q8_0 \
  --cache-reuse 256 \
  -np 1 \
  --port 8080
```

`SGF_MODEL=... SGF_LLAMA_PORT=8081 ./scripts/start_llama.sh` overrides the model
or port. On Windows, run the same `llama-server` command in PowerShell.

### 3. Start the SGF proxy

```bash
./scripts/start_sgf.sh
# or: python -m uvicorn sgf_local.server:app --host 127.0.0.1 --port 8090
```

The proxy exposes an OpenAI-compatible endpoint on
`http://127.0.0.1:8090/v1/chat/completions`. It forwards generation parameters
(temperature, `max_tokens`, samplers, …) untouched and adds an `sgf` metadata
object to non-streaming responses.

### 4. Chat

```bash
python -m sgf_local.cli
# or point any client at http://127.0.0.1:8090/v1
```

CLI slash commands:

| command | effect |
|---|---|
| `/stats` | turns, tokens, well masses, orbital size, DB size, last recall and `llama.cpp` tok/s |
| `/wells` | full gravity field with masses and gists |
| `/recall <query>` | dry-run orbital recall, no LLM call |
| `/reset` | archive the DB and start fresh |
| `/help`, `/exit` | |

Example with `curl`:

```bash
curl http://127.0.0.1:8090/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"local","messages":[{"role":"user","content":"Which port does staging Kafka use?"}]}'
```

**Open WebUI:** Settings → Connections → OpenAI API base URL
`http://127.0.0.1:8090/v1`, API key `local`, model `sgf-local`.
**SillyTavern:** Chat Completion → Custom (OpenAI-compatible) → same base URL.
Clients may keep sending their full history; unseen messages are absorbed once
(hash-deduplicated) and SGF owns the zones.

### 5. Test

```bash
pytest -q
```

`24 passed` in ~3 s (hash backend; the optional `fastembed` smoke test is skipped
when the model cannot be downloaded). The suite covers:

1. **Bounded memory invariant** — 150 synthetic exchanges (~40k tokens):
   `len(wells) ≤ 24`, `len(recent) ≤ 8`, prompt strictly below 3 600 tokens.
2. **Gravitational merging** — 10 similar turns collapse into one well with
   `mass == 10`.
3. **Needle-in-a-haystack recall** — a port fact at turn 2 is found after 80
   distractor turns; rank 1, exact verbatim text, ≥ 0.48 similarity.
4. **Prefix-cache stability** — Zone 1 + Zone 2 are byte-identical across turns
   where the well set does not change, even while merges increase `mass`.
5. Proxy behaviour (SSE passthrough, ingestion, metadata, 502 on upstream
   failure), specificity detection, recall dedupe/placement, budgeting, reset,
   env/`.env` parsing and the optional background summarizer.

Measured in this workspace: 150 exchanges → 24 wells, prompt ≈ 3.1k estimated
tokens, orbital search over 156 records in **1.7 ms**, SQLite writes in WAL mode.
At 20 000 archived records the first matrix load takes ~128 ms and each search
~1.0 ms; appending a newly archived record to the in-RAM matrix costs ~1.3 ms
(including embedding and the WAL commit).

---

### This machine: Nanbeige4.3-3B

The model is downloaded to `models/Nanbeige4.3-3B-Q4_K_M.gguf` (2.6 GiB) and
`.env` is tuned for it:

- `MAX_CONTEXT_TOKENS=2800` leaves room for a ~768-token reply inside `-c 4096`
- `SGF_LLAMA_EXTRA_PAYLOAD` caps `max_tokens` and sets
  `chat_template_kwargs.enable_thinking=false` (Nanbeige thinks by default and
  would otherwise fill the window with reasoning)
- KV cache is `q5_1/q5_1`, the quantised-KV target of this checkpoint

One command (starts both servers, waits for health, opens the chat client, and
stops everything when you exit):

```powershell
.\scripts\run.ps1
```

If the model file is missing, fetch it with the bundled resumable downloader:

```powershell
.\scripts\download_model.ps1
```

Or run the pieces manually:

```powershell
.\scripts\start_llama.ps1     # terminal 1: llama-server on :8080
.\scripts\start_sgf.ps1       # terminal 2: SGF proxy on :8090
python -m sgf_local.cli       # terminal 3: chat
```

If `llama-server` reports CUDA out-of-memory, offload fewer layers and shrink the
context, then lower the SGF budget to match:

```powershell
.\scripts\start_llama.ps1 -GpuLayers 32 -Ctx 3072
# .env: MAX_CONTEXT_TOKENS=2000
```

The 4 GB card has ~3.2 GB free after Windows' desktop compositor, so the default
`-ngl 99 -c 4096` profile is close to the limit; the scripts read the logs under
`logs\` if startup fails.

**GPU selection matters.** The installed `llama.cpp` is a Vulkan build exposing
both `Vulkan0` (RTX 3050) and `Vulkan1` (Intel UHD). The scripts pass
`--device Vulkan0 --split-mode none`; without that, llama.cpp picked the Intel
iGPU and generation dropped to ~2 tok/s. On this machine the tuned profile
measures ~24-26 tok/s generation and ~600-700 tok/s prompt evaluation (cache
miss) at about 2.9 GB VRAM used.

**One slot.** `-np 1` gives the whole 4096-token window to the single SGF
conversation; the default of four parallel slots would split it.

### Coding-agent API (tool calls, larger window)

For an external coding agent, keep the API up without the chat CLI:

```powershell
.\scripts\serve.ps1                          # 16K window, 13000 prompt budget, 2048 reply cap
.\scripts\serve.ps1 -Ctx 12288 -Budget 9000  # smaller footprint, if needed
.\scripts\stop.ps1                           # stop both servers
```

- base URL: `http://127.0.0.1:8090/v1`
- model: `sgf-local` (the proxy accepts any model name)
- API key: any value

`serve.ps1` enables `SGF_AGENT_PASSTHROUGH=1`: tool definitions, assistant
`tool_calls`, and `tool` result messages are forwarded verbatim, because SGF's
compressed zones would otherwise drop the tool chain and break the agent loop.
Plain text turns are still ingested into long-term memory. Requests without
tools use the compressed four-zone prompt as usual.

**Per-request context reality check.** 1M tokens per request is impossible on
this GPU; the KV cache alone would be ~33 GiB:

| `-c` | KV (q5_1) | Result |
|---|---|---|
| 4 096 | 132 MiB | CLI profile |
| 8 192 | 264 MiB | lighter profile |
| 12 288 | 396 MiB | smaller profile |
| 16 384 | 528 MiB | **agent default; ~1.3 GiB VRAM free** |
| 24 576 | 792 MiB | fails to create context |
| 1 048 576 | ~33 GiB | impossible |

The model supports 512K natively, but 512K of KV is ~16.5 GiB at q5_1. SGF's
answer is different: the **per-call context stays fixed** while conversation
memory grows on disk, so >1M tokens of *history* is fine. A coding agent still
has to keep each request's files and tool output inside the 16K window — SGF
cannot compress a 1M-token repository into 13K tokens without losing code.
(If you meant 1M *parameters*, the model is 3B non-embedding / 4B total, so that
is already satisfied.)

### Pi coding agent

Pi 1.10 is installed and configured with a `sgf` provider in
`%USERPROFILE%\.pi\agent\models.json` (backup: `models.json.bak-*`):

- provider: `sgf`
- model: `sgf-local`
- base URL: `http://127.0.0.1:8090/v1`
- context window: 16,384 · max output: 2,048 · thinking off

Start the API, then use the launcher from the project root:

```powershell
.\scripts\serve.ps1     # terminal 1 (keep running)
.\scripts\pi-sgf.ps1    # terminal 2 (interactive)
.\scripts\pi-sgf.ps1 -p "Explain this repo"   # one-shot
```

On this machine `pi-sgf` is also installed on PATH and wraps `scripts\pi-sgf.ps1`.

**Do not use bare `pi` for this provider.** Your installed packages
(`pi-web-access`, `rpiv-todo`, `context-mode`) add a **12.3K-token** tool/system
prompt. At 8K it returns 400; at 16K it technically fits but the 3B model does
not handle that full tool catalog reliably. `pi-sgf` passes
`--no-extensions --no-skills --no-mcp`, keeping the four core tools
(`read`, `bash`, `edit`, `write`) and a ~3.5K prompt. The full read → edit → run
loop is verified end to end.

If you want extensions/tools, use a larger GPU/context model; they do not fit
this 4 GB profile.

While tools are active, SGF runs in agent passthrough mode: Pi's system prompt,
tool definitions and tool results are forwarded verbatim, and Pi owns context
compaction. SGF still stores the text turns, but its compressed four-zone prompt
is bypassed for that request, so Pi sessions do not get orbital recall inserted
mid-loop. Use the SGF chat CLI/API for long-term-memory conversations.

---

## Benchmark

`benchmarks/` contains a reproducible needle-retrieval benchmark for the memory
layer (not RULER, and not the paper's tensor-level KV replacement):

- synthetic conversations from **8K to 4M tokens**, seed 42
- 24 unique facts (ports, paths, versions, keys) planted outside the recent window
- real CPU embeddings (`BAAI/bge-small-en-v1.5`), top-4 cosine recall
- optional end-to-end answers from the local model, with and without SGF
- asserts `wells ≤ 24`, `recent ≤ 8`, `prompt < 4K` on every scale

```bash
python benchmarks/benchmark_sgf.py --backend fastembed \
  --scales 8192,32768,131072,524288,1048576,4194304 \
  --keep-memory --e2e --e2e-questions 6
python benchmarks/make_visuals.py
```

Results land in `benchmarks/results/` (`json`, `csv`, `md`). Generated charts
and animations (for example `benchmarks/visuals/`) are local-only and
gitignored; rebuild the matplotlib set with `python benchmarks/make_visuals.py`.
The thread draft is `benchmarks/x_thread.md`.

Generated media, local model files, `.env`, logs, SQLite data, `node_modules`
and render scratch are gitignored; only source, results and docs are versioned.

Measured headline (seed 42, this machine): exact-fact **recall@4 stays at 100%**
through the tested scales (8K→4M), with **~6 ms** median orbital search and a
prompt that never exceeds 4K tokens. At 4M tokens the full q5_1 KV cache would
need **132 GiB**; the SGF proxy stays pinned at **264 MiB** (8K window) — a
**~512×** reduction in KV memory, flat as history grows. End-to-end, the local
3B model answers **100%** of 6 buried facts with SGF vs **17%** without memory.

---

## Configuration

Settings come from `.env` then the environment (environment wins). Only the
first block needs editing in most setups.

| variable | default | meaning |
|---|---|---|
| `LLAMA_SERVER_URL` | `http://127.0.0.1:8080/v1/chat/completions` | upstream endpoint |
| `EMBED_MODEL` | `BAAI/bge-small-en-v1.5` | CPU embedding model |
| `SGF_EMBED_BACKEND` | `auto` | `auto`, `fastembed`, `hash` |
| `MAX_WELLS` | `24` | gravity field capacity |
| `RECENT_TURNS` | `4` | verbatim exchanges in Zone 3 |
| `SIM_THRESHOLD` | `0.76` | merge cosine threshold |
| `ORBITAL_TOP_K` | `4` | recall snippets per query |
| `ORBITAL_MIN_SIM` | `0.48` | recall cosine floor |
| `MAX_CONTEXT_TOKENS` | `3600` | soft prompt budget (≈500 headroom in 4096) |
| `DATA_DIR` | `./sgf_data` | SQLite directory |
| `SGF_SPECIFICITY_THRESHOLD` | `0.30` | immediate-archive threshold |
| `SGF_ZONE2_REFRESH_ON_MERGE` | `0` | refresh Zone 2 bytes after every merge |
| `SGF_MICRO_SUMMARIZER` | `0` | run a supplied gist summarizer on a background thread |
| `SGF_CHARS_PER_TOKEN` | `4.0` | token estimator |
| `SGF_PROXY_HOST` / `SGF_PROXY_PORT` | `127.0.0.1` / `8090` | proxy bind address |
| `SGF_REQUEST_TIMEOUT` | `300` | upstream timeout (seconds) |
| `SGF_SYSTEM_ANCHOR` | built-in | override the anchor persona/instructions |
| `SGF_INCLUDE_METADATA` | `1` | add the `sgf` object to responses |

The gist merge is extractive by default. For LLM-style gists, construct the
engine with a callback:

```python
from sgf_local.memory import SemanticGravityMemory
mem = SemanticGravityMemory(summarizer=lambda old, new: my_summarizer(old, new))
```

With `SGF_MICRO_SUMMARIZER=1` that callback runs on a background thread and the
gist is swapped in atomically, so ingestion never blocks on generation.

### HTTP API

| method | path | purpose |
|---|---|---|
| `POST` | `/v1/chat/completions` | drop-in OpenAI chat (streaming and non-streaming) |
| `GET` | `/v1/models` | compatibility stub (`sgf-local`) |
| `GET` | `/sgf/stats` | turns, tokens, wells, orbital count, DB size, last recall |
| `GET` | `/sgf/recall?query=…&top_k=4&min_sim=0.48` | dry-run recall |
| `POST` | `/sgf/reset?archive=true` | archive and reset |
| `GET` | `/health` | liveness |

---

## Design notes and limitations

* **Prefix snapshot trade-off.** Wells update in SQLite/RAM on every merge, but
  the prompt-visible rendering only refreshes on a structural change. This keeps
  the Zone 2 byte range cacheable. Opt into fresher text with
  `SGF_ZONE2_REFRESH_ON_MERGE=1`.
* **Token estimates.** `MAX_CONTEXT_TOKENS` uses a ~4 chars/token estimate, not
  the model tokenizer. 3 600 leaves ≈500 tokens of headroom under `-c 4096` for
  template overhead; the budget loop trims the oldest recent turns (keeping the
  last exchange), then recall hits, then gists before it ever truncates the
  current query.
* **Orbital matrix in RAM.** The vectorised search keeps a contiguous
  `(N, 384)` float32 matrix in RAM (~1.5 KB/record). It never touches the GPU;
  for extremely large archives, shard it or switch to an ANN index.
* **One conversation per database.** Use separate `DATA_DIR`s for multiple
  personas/sessions, or `/reset` between them.
* **Hash fallback is lexical.** It keeps the memory invariants hermetic for
  tests, but real semantic recall needs `fastembed`. Set
  `SGF_EMBED_BACKEND=fastembed` to fail loudly instead of falling back.
* **Gists are summaries.** Verbatim values come from orbital recall, exactly as
  the paper intends; the anchor instructs the model not to invent details the
  field only gestures at.

---

## License

**Apache License 2.0** — see [LICENSE](LICENSE) and [NOTICE](NOTICE).
Copyright 2026 Jitesh Kanojia.

This is an independent implementation of the ideas in arXiv:2612.17084, not
affiliated with or endorsed by the paper's author. Third-party components keep
their own licenses (`llama.cpp`: MIT, `fastembed`: Apache-2.0,
`BAAI/bge-small-en-v1.5`: MIT).

---

## References

1. Curtis Siemens. *Fixed Memory, Long Context: Semantic Gravity Fields for
   Unmodified Language Models.* arXiv:2612.17084 [cs.CL], December 2026.
   <https://arxiv.org/abs/2612.17084>
   DOI: <https://doi.org/10.48550/arXiv.2612.17084>
2. `llama.cpp` — `llama-server` and prefix caching:
   <https://github.com/ggml-org/llama.cpp>
3. `fastembed` (CPU ONNX embeddings): <https://github.com/qdrant/fastembed>
4. BAAI `bge-small-en-v1.5`:
   <https://huggingface.co/BAAI/bge-small-en-v1.5>
