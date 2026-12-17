"""
JEEQGen entry point.

Usage:
    python run.py                      # default host 127.0.0.1, port 5051
    python run.py --port 8080
    python run.py --host 0.0.0.0 --port 8080

Environment variables:
    JEEQGEN_HOST   (default 127.0.0.1)
    JEEQGEN_PORT   (default 5051)
"""

import argparse
import os

import uvicorn

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run JEEQGen web app.")
    parser.add_argument(
        "-p", "--port", type=int,
        default=int(os.environ.get("JEEQGEN_PORT", 5051)),
        help="Port to bind (default: 5051, or $JEEQGEN_PORT)",
    )
    parser.add_argument(
        "--host", default=os.environ.get("JEEQGEN_HOST", "127.0.0.1"),
        help="Host to bind (default: 127.0.0.1)",
    )
    args = parser.parse_args()
    print(f"Starting JEEQGen on http://{args.host}:{args.port}")
    uvicorn.run("web.server:app", host=args.host, port=args.port, reload=False)
