"""Start the local demo: python run.py"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

import uvicorn  # noqa: E402

from roadsentinel.app import create_app  # noqa: E402

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    # Loopback only: the app has no sign-in.
    uvicorn.run(create_app(), host="127.0.0.1", port=args.port)
