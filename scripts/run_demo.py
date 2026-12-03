"""Start the service on the private demo segments, from any terminal. Local only.

  uv run python scripts/run_demo.py            # data/demo_segments on http://127.0.0.1:8000/

It sets HTS_REFERENCE_DIR itself, so no shell-specific variable syntax is needed.
"""
from __future__ import annotations

import argparse
import os
import sys

import uvicorn

from humtosong.paths import DATA


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=8000)
    a = ap.parse_args(argv)
    ref = DATA / "demo_segments"
    if not (ref / "manifest.json").is_file():
        print(f"missing {ref}: build it with `demo_private.py segments data/private/segments.csv`")
        return 1
    os.environ["HTS_REFERENCE_DIR"] = str(ref)
    print(f"songs from {ref}\nopen http://127.0.0.1:{a.port}/")
    uvicorn.run("humtosong.service.app:app", host="127.0.0.1", port=a.port, access_log=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
