"""Convenience entry point: `uv run main.py [gui|bench|list]`."""

import sys

from llm_game_bench.cli import main

if __name__ == "__main__":
    sys.exit(main())
