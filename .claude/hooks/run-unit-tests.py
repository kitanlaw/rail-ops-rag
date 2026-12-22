#!/usr/bin/env python3
"""PostToolUse hook: after Claude edits Python in railrag/ or tests/, run the fast unit tests.

Exit code 2 feeds the failure back to Claude so it fixes the break before moving on.
"""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
WATCHED = ("railrag/", "tests/")


def main() -> int:
    try:
        event = json.load(sys.stdin)
    except json.JSONDecodeError:
        return 0
    path = str(event.get("tool_input", {}).get("file_path", ""))
    rel = path.replace(str(ROOT) + "/", "")
    if not (rel.endswith(".py") and rel.startswith(WATCHED)):
        return 0
    python = ROOT / ".venv" / "bin" / "python"
    cmd = [str(python if python.exists() else sys.executable), "-m", "pytest", "-m", "not slow", "-q", "-x"]
    proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=120)
    if proc.returncode != 0:
        print(f"Unit tests failed after editing {rel}:\n{proc.stdout[-3000:]}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
