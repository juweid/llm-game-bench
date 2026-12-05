"""Standalone probe script to test Bifrost's `/v1/decisions` endpoint via the OpenAI SDK.

Usage:
    1. Fill in BIFROST_BASE_URL and BIFROST_API_KEY in `.env`.
    2. Run:
         .venv\\Scripts\\python.exe scripts\\test_bifrost_decisions.py
       Or test a specific model name:
         .venv\\Scripts\\python.exe scripts\\test_bifrost_decisions.py --model gemini-decision-1
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

from dotenv import load_dotenv
from openai import APIConnectionError, APIStatusError, OpenAI

SAMPLE_INPUT = """\
You are playing 2048 on a 4x4 grid. Tiles slide in the chosen direction and equal adjacent tiles merge.
Goal: maximize score, keep the highest tile in a corner, and avoid getting stuck.

Current board (score=124, turn=18):
   2    4    8   16
   0    2    4    8
   0    0    2    2
   0    0    0    0
"""


def main() -> int:
    load_dotenv()

    parser = argparse.ArgumentParser(description="Test OpenAI SDK `client.decisions.create` against Bifrost.")
    parser.add_argument(
        "--base-url",
        default=os.getenv("BIFROST_BASE_URL", ""),
        help="Bifrost OpenAI-compatible base URL (default: BIFROST_BASE_URL from .env).",
    )
    parser.add_argument(
        "--api-key",
        default=os.getenv("BIFROST_API_KEY", ""),
        help="Bifrost API / virtual key (default: BIFROST_API_KEY from .env).",
    )
    parser.add_argument(
        "--model",
        default=os.getenv("BIFROST_DECISION_MODEL", "gemini/gemini-decision-1"),
        help="Decision model identifier (default: BIFROST_DECISION_MODEL from .env).",
    )
    args = parser.parse_args()

    if not args.base_url or "your-bifrost-server" in args.base_url:
        print("ERROR: Set BIFROST_BASE_URL in `.env` (or pass --base-url) before running.")
        return 1

    client = OpenAI(
        base_url=args.base_url,
        api_key=args.api_key or "dummy",
    )

    print(f"POST {args.base_url.rstrip('/')}/decisions")
    print(f"Model: {args.model}\n")

    t0 = time.perf_counter()
    try:
        raw_resp = client.decisions.with_raw_response.create(
            model=args.model,
            input=SAMPLE_INPUT,
            questions=[
                {
                    "type": "choice",
                    "name": "next_move",
                    "instructions": "Choose the single best next move for this 2048 board.",
                    "choices": [
                        {"value": "UP", "description": "Slide and merge tiles upward."},
                        {"value": "DOWN", "description": "Slide and merge tiles downward."},
                        {"value": "LEFT", "description": "Slide and merge tiles left."},
                        {"value": "RIGHT", "description": "Slide and merge tiles right."},
                    ],
                }
            ],
        )
    except APIStatusError as exc:
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        print(f"HTTP Error {exc.status_code} ({elapsed_ms:.1f} ms)")
        print("Response body:")
        print(exc.response.text)
        return 1
    except APIConnectionError as exc:
        print(f"Connection error: {exc}")
        return 1

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    print(f"HTTP {raw_resp.status_code} in {elapsed_ms:.1f} ms")
    print("\n--- Raw JSON Response ---")
    try:
        print(json.dumps(json.loads(raw_resp.text), indent=2))
    except json.JSONDecodeError:
        print(raw_resp.text)

    print("\n--- Parsed OpenAI SDK `Decision` ---")
    try:
        parsed = raw_resp.parse()
    except Exception as exc:
        print(f"SDK parsing failed (schema mismatch with OpenAI Decision): {exc!r}")
        return 1

    print(f"model: {parsed.model}")
    if parsed.usage is not None:
        print(
            f"usage: input={parsed.usage.input_tokens}, "
            f"output={parsed.usage.output_tokens}, "
            f"total={parsed.usage.total_tokens}"
        )
    for ans in parsed.answers:
        if ans.type == "choice":
            probs = ", ".join(f"{p.value}={p.probability:.4f}" for p in ans.probabilities)
            print(f"[{ans.name}] choice={ans.choice!r} conf={ans.confidence:.4f} | {probs}")
        else:
            print(f"[{ans.name}] {ans}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
