"""Interactive terminal chat client for the SGF memory proxy.

Usage::

    python -m sgf_local.cli
    python -m sgf_local.cli --url http://127.0.0.1:8090/v1/chat/completions

Slash commands: ``/stats``, ``/wells``, ``/recall <query>``, ``/reset``,
``/help``, ``/exit``.
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any, Iterable

import requests

from .config import Settings

__all__ = ["ChatCLI", "main"]

BANNER = r"""
  ____   ____ _____    _                    _
 / ___| / ___|  ___|  | |    ___   ___  __ _| |
 \___ \| |  _| |_     | |   / _ \ / __|/ _` | |
  ___) | |_| |  _|    | |__| (_) | (__| (_| | |
 |____/ \____|_|      |_____\___/ \___|\__,_|_|

 Semantic Gravity Fields memory proxy - type /help for commands
"""

HELP = """Slash commands:
  /stats            memory footprint, well masses, orbital size, last llama.cpp timings
  /wells            inspect every active Semantic Gravity Field well
  /recall <query>   dry-run orbital recall (no LLM call)
  /reset            archive the memory DB and start fresh
  /help             show this help
  /exit, /quit      leave the chat"""


def _format_bytes(size: int) -> str:
    value = float(size)
    for unit in ("B", "KB", "MB", "GB"):
        if value < 1024.0:
            return f"{value:.1f} {unit}"
        value /= 1024.0
    return f"{value:.1f} TB"


class ChatCLI:
    """Small, dependency-light REPL around the proxy endpoints."""

    def __init__(
        self,
        proxy_url: str,
        *,
        system_prompt: str | None = None,
        stream: bool = False,
        timeout: float = 300.0,
        model: str = "local",
    ) -> None:
        self.proxy_url = proxy_url.rstrip("/")
        base = self.proxy_url
        for suffix in ("/v1/chat/completions", "/v1"):
            if base.endswith(suffix):
                base = base[: -len(suffix)]
                break
        self.base_url = base.rstrip("/")
        self.system_prompt = system_prompt
        self.stream = stream
        self.timeout = timeout
        self.model = model
        self.last_timings: dict[str, Any] = {}
        self.last_sgf: dict[str, Any] = {}

    # ------------------------------------------------------------------ loop
    def run(self) -> int:
        print(BANNER)
        while True:
            try:
                line = input("you> ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                return 0
            if not line:
                continue
            if line.startswith("/"):
                if not self._command(line):
                    return 0
                continue
            try:
                self.send(line)
            except requests.RequestException as exc:
                print(f"[proxy error] {exc}\n", file=sys.stderr)

    def _command(self, line: str) -> bool:
        command, _, argument = line.partition(" ")
        command = command.lower()
        argument = argument.strip()
        if command in {"/exit", "/quit", "/q"}:
            return False
        if command in {"/help", "/?"}:
            print(HELP)
        elif command == "/stats":
            self.print_stats()
        elif command == "/wells":
            self.print_wells()
        elif command == "/recall":
            if not argument:
                print("usage: /recall <query>")
            else:
                self.print_recall(argument)
        elif command == "/reset":
            self.reset()
        else:
            print(f"unknown command {command!r}; try /help")
        return True

    # ------------------------------------------------------------------ chat
    def _payload(self, query: str) -> dict[str, Any]:
        messages: list[dict[str, str]] = []
        if self.system_prompt:
            messages.append({"role": "system", "content": self.system_prompt})
        messages.append({"role": "user", "content": query})
        return {
            "model": self.model,
            "messages": messages,
            "stream": self.stream,
            "temperature": 0.7,
        }

    def send(self, query: str) -> None:
        if self.stream:
            self._send_streaming(query)
            return

        response = requests.post(
            self.proxy_url, json=self._payload(query), timeout=self.timeout
        )
        response.raise_for_status()
        data = response.json()
        choices = data.get("choices") or []
        content = ""
        if choices:
            content = (choices[0].get("message") or {}).get("content") or ""
        print(f"bot> {content.strip()}\n")
        self.last_timings = data.get("timings") or {}
        self.last_sgf = data.get("sgf") or {}
        self._print_turn_meta()

    def _send_streaming(self, query: str) -> None:
        print("bot> ", end="", flush=True)
        collected: list[str] = []
        with requests.post(
            self.proxy_url,
            json=self._payload(query),
            stream=True,
            timeout=(10.0, self.timeout),
        ) as response:
            response.raise_for_status()
            for raw_line in response.iter_lines():
                line = (
                    raw_line.decode("utf-8", "replace")
                    if isinstance(raw_line, bytes)
                    else raw_line
                )
                if not line.startswith("data:"):
                    continue
                chunk = line[5:].strip()
                if not chunk or chunk == "[DONE]":
                    continue
                try:
                    event = json.loads(chunk)
                except json.JSONDecodeError:
                    continue
                for choice in event.get("choices") or []:
                    piece = (choice.get("delta") or {}).get("content")
                    if isinstance(piece, str):
                        collected.append(piece)
                        print(piece, end="", flush=True)
        print("\n")
        if collected:
            print(f"[streamed {len(''.join(collected))} chars; run /stats for memory state]\n")

    def _print_turn_meta(self) -> None:
        timings = self.last_timings
        if timings:
            prompt_n = timings.get("prompt_n", "?")
            prompt_tps = timings.get("prompt_per_second")
            gen_n = timings.get("predicted_n", "?")
            gen_tps = timings.get("predicted_per_second")
            prompt_part = (
                f"prompt {prompt_n} tok @ {prompt_tps:.1f} tok/s"
                if isinstance(prompt_tps, (int, float))
                else f"prompt {prompt_n} tok"
            )
            gen_part = (
                f"gen {gen_n} tok @ {gen_tps:.1f} tok/s"
                if isinstance(gen_tps, (int, float))
                else f"gen {gen_n} tok"
            )
            print(f"[llama.cpp] {prompt_part} | {gen_part}")

        sgf = self.last_sgf
        if sgf:
            print(
                "[sgf] "
                f"{sgf.get('active_wells', '?')} wells | "
                f"{sgf.get('recall_hits', 0)} orbital hits | "
                f"~{sgf.get('estimated_prompt_tokens', '?')} prompt tok | "
                f"recall {sgf.get('recall_latency_ms', '?')} ms"
            )
        print()

    # ------------------------------------------------------------- diagnostics
    def _get(self, path: str, **params: Any) -> dict[str, Any]:
        response = requests.get(
            f"{self.base_url}{path}", params=params, timeout=30.0
        )
        response.raise_for_status()
        return response.json()

    def fetch_stats(self) -> dict[str, Any]:
        return self._get("/sgf/stats")

    def print_stats(self) -> None:
        try:
            stats = self.fetch_stats()
        except requests.RequestException as exc:
            print(f"[proxy error] {exc}\n", file=sys.stderr)
            return
        wells = stats.get("active_wells") or []
        weights = ", ".join(
            f"W{well['well_id']:03d}:{well['mass']}" for well in wells
        ) or "none"
        print("\nSGF memory")
        print(f"  turns ingested  : {stats.get('total_turns_ingested', 0)}")
        print(f"  messages        : {stats.get('total_messages_ingested', 0)}")
        print(f"  tokens processed: {stats.get('total_tokens_processed', 0):,}")
        print(
            f"  gravity wells   : {stats.get('well_count', 0)}/"
            f"{stats.get('max_wells', '?')}  ({weights})"
        )
        print(f"  orbital records : {stats.get('orbital_record_count', 0):,}")
        print(f"  recent window   : {stats.get('recent_messages', 0)} messages")
        print(f"  SQLite size     : {_format_bytes(int(stats.get('db_size_bytes', 0)))}")
        print(
            f"  last recall     : {stats.get('last_recall_latency_ms', 0)} ms "
            f"({stats.get('last_recall_hits', 0)} hits)"
        )
        if self.last_timings:
            prompt_tps = self.last_timings.get("prompt_per_second")
            gen_tps = self.last_timings.get("predicted_per_second")
            print(
                "  last llama.cpp  : "
                f"prompt {prompt_tps if prompt_tps is not None else '?'} tok/s | "
                f"gen {gen_tps if gen_tps is not None else '?'} tok/s"
            )
        print()

    def print_wells(self) -> None:
        try:
            stats = self.fetch_stats()
        except requests.RequestException as exc:
            print(f"[proxy error] {exc}\n", file=sys.stderr)
            return
        wells = stats.get("active_wells") or []
        if not wells:
            print("\n(the Semantic Gravity Field is empty)\n")
            return
        print(f"\nSemantic Gravity Field - {len(wells)} well(s)\n")
        for well in wells:
            print(
                f"  W{well['well_id']:03d}  mass {well['mass']:>3}  "
                f"last turn {well['last_updated_turn']:>5}"
            )
            print(f"        {well['gist']}")
        print()

    def print_recall(self, query: str) -> None:
        try:
            data = self._get(
                "/sgf/recall", query=query, top_k=10, min_sim=0.0
            )
        except requests.RequestException as exc:
            print(f"[proxy error] {exc}\n", file=sys.stderr)
            return
        hits = data.get("hits") or []
        print(f"\nOrbital recall for {query!r} - {len(hits)} hit(s) "
              f"in {data.get('latency_ms', '?')} ms\n")
        for hit in hits:
            text = " ".join(str(hit["text"]).split())
            if len(text) > 220:
                text = text[:217] + "..."
            print(
                f"  sim {hit['score']:.3f}  turn {hit['turn_idx']} "
                f"({hit['role']}): {text}"
            )
        if not hits:
            print(
                "  no recall hits (orbital archive is empty, or every match is "
                "still inside the recent window)"
            )
        print()

    def reset(self) -> None:
        answer = input("Archive the current memory DB and start fresh? [y/N] ")
        if answer.strip().lower() not in {"y", "yes"}:
            print("cancelled\n")
            return
        try:
            response = requests.post(
                f"{self.base_url}/sgf/reset", params={"archive": "true"}, timeout=30.0
            )
            response.raise_for_status()
            data = response.json()
        except requests.RequestException as exc:
            print(f"[proxy error] {exc}\n", file=sys.stderr)
            return
        print(f"memory reset; archived to {data.get('archived')}\n")


def _parse_args(argv: Iterable[str] | None = None) -> argparse.Namespace:
    defaults = Settings.from_env()
    parser = argparse.ArgumentParser(
        description="Interactive chat client for the SGF memory proxy."
    )
    parser.add_argument(
        "--url",
        default=f"http://{defaults.proxy_host}:{defaults.proxy_port}/v1/chat/completions",
        help="OpenAI-compatible proxy endpoint",
    )
    parser.add_argument("--system", default=None, help="optional system prompt")
    parser.add_argument("--model", default="local", help="model name passed through")
    parser.add_argument(
        "--stream", action="store_true", help="stream tokens (timings unavailable)"
    )
    parser.add_argument("--timeout", type=float, default=defaults.request_timeout)
    return parser.parse_args(list(argv) if argv is not None else None)


def main(argv: Iterable[str] | None = None) -> int:
    # Windows consoles/pipes often use a legacy code page; model output may
    # contain emoji or CJK characters. Never crash on unencodable glyphs.
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(errors="replace")
        except (AttributeError, ValueError):  # pragma: no cover - exotic streams
            pass

    args = _parse_args(argv)
    cli = ChatCLI(
        args.url,
        system_prompt=args.system,
        stream=args.stream,
        timeout=args.timeout,
        model=args.model,
    )
    return cli.run()


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
