"""
run.py
──────
Convenience script to launch the FastAPI server with uvicorn.

Usage:
    python run.py                      # default: localhost:8000
    python run.py --host 0.0.0.0 --port 8080
    python run.py --reload             # auto-reload on file change (dev mode)
"""

from __future__ import annotations

import argparse
import sys


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Agentic AI Document Review API server")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8000, help="Bind port (default: 8000)")
    parser.add_argument("--reload", action="store_true", help="Enable auto-reload (development only)")
    parser.add_argument("--workers", type=int, default=1, help="Number of uvicorn workers")
    return parser.parse_args()


def main() -> None:
    try:
        import uvicorn
    except ImportError:
        print("ERROR: uvicorn is not installed. Run: pip install uvicorn[standard]")
        sys.exit(1)

    args = parse_args()

    print(f"""
╔══════════════════════════════════════════════════════╗
║     Agentic AI Document Review System  v1.0.0       ║
╠══════════════════════════════════════════════════════╣
║  API Docs  →  http://{args.host}:{args.port}/docs          ║
║  ReDoc     →  http://{args.host}:{args.port}/redoc         ║
╚══════════════════════════════════════════════════════╝
""")

    uvicorn.run(
        "app.main:app",
        host=args.host,
        port=args.port,
        reload=args.reload,
        workers=args.workers if not args.reload else 1,
        log_level="info",
    )


if __name__ == "__main__":
    main()
