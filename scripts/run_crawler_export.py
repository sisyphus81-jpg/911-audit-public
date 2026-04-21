from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.data.crawler import LotterySpider
from src.utils import AppConfig, PathManager, setup_logging


def main() -> None:
    parser = argparse.ArgumentParser(description="大乐透爬虫导出脚本")
    parser.add_argument("--start-issue", default="1")
    parser.add_argument("--end-issue", default=None)
    parser.add_argument("--enrich-secondary-order", action="store_true")
    parser.add_argument("--enrich-gd-detail", action="store_true")
    parser.add_argument("--max-workers", type=int, default=None)
    args = parser.parse_args()

    config = AppConfig(ROOT_DIR)
    paths = PathManager(config)
    paths.ensure_dirs()
    setup_logging(paths.logs_dir, level=str(config.get("app.log_level", "INFO")))

    spider = LotterySpider(config=config, paths=paths)
    if args.max_workers:
        config.set("crawler.max_workers", int(args.max_workers))
    summary = spider.fetch_and_export(
        start_issue=str(args.start_issue),
        end_issue=args.end_issue,
        enrich_secondary_order=bool(args.enrich_secondary_order),
        enrich_gd_detail=bool(args.enrich_gd_detail),
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
