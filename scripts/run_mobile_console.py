from __future__ import annotations

import argparse
import sys
from pathlib import Path

import uvicorn

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.mobile_console import create_app
from src.utils import AppConfig


def main() -> None:
    config = AppConfig(ROOT_DIR)
    parser = argparse.ArgumentParser(description="启动大乐透手机网页工作台")
    parser.add_argument("--host", default=str(config.get("mobile_console.host", "0.0.0.0")))
    parser.add_argument("--port", type=int, default=int(config.get("mobile_console.port", 8765)))
    args = parser.parse_args()

    app = create_app()
    uvicorn.run(app, host=str(args.host), port=int(args.port), log_level="info")


if __name__ == "__main__":
    main()
