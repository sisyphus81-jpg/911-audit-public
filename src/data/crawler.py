from __future__ import annotations

import json
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from typing import Any

import requests
import urllib3
from bs4 import BeautifulSoup

from src.utils import AppConfig, PathManager, get_logger

from .cleaner import DataCleaner
from .schemas import RawDraw
from .validator import DataValidator


urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

logger = get_logger(__name__)

DEFAULT_MACHINE_MODEL = "维纳斯3代"
DEFAULT_MACHINE_SET_ID = 1
KNOWN_BACKUP_MACHINE_ISSUES: dict[str, dict[str, str | int]] = {
    "13064": {
        "machine_set_id": 2,
        "source": "media/fault-switch-backup",
        "note": "2013-06-05 大乐透第13064期摇奖机故障后更换备用摇奖机",
    }
}


class LotterySpider:
    def __init__(
        self,
        config: AppConfig,
        paths: PathManager,
        validator: DataValidator | None = None,
    ):
        self.config = config
        self.paths = paths
        self.validator = validator or DataValidator()
        self.cleaner = DataCleaner(self.validator)

        self.session = requests.Session()
        self.session.verify = bool(self.config.get("crawler.verify_ssl", False))
        self.request_headers = {
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) "
                "Chrome/123.0.0.0 Safari/537.36"
            ),
            "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.8",
            "Referer": "https://kaijiang.500.com/",
        }
        self.session.headers.update(self.request_headers)
        self.base_url = self.config.get("crawler.base_url", "https://datachart.500.com")
        self.detail_base_url = "https://kaijiang.500.com"
        self.gd_detail_base_url = "https://www.gdlottery.cn"
        self.secondary_base_url = "https://api.js-lottery.com"
        self.encoding = self.config.get("crawler.encoding", "gb2312")
        self.timeout = int(self.config.get("crawler.timeout", 30))
        self.parser_version = self.config.get("crawler.parser_version", "crawler-only-v1")

    def _history_url(self, start_issue: str, end_issue: str) -> str:
        return f"{self.base_url}{self.config.get('crawler.history_path')}?start={start_issue}&end={end_issue}"

    def _latest_url(self) -> str:
        return f"{self.base_url}{self.config.get('crawler.latest_page')}"

    def _outball_url(self) -> str:
        return f"{self.base_url}{self.config.get('crawler.outball_path')}?limit=10000&sort=desc"

    def _detail_url(self, issue_id: str) -> str:
        return f"{self.detail_base_url}/shtml/dlt/{issue_id}.shtml"

    def _gd_detail_url(self, issue_id: str) -> str:
        return f"{self.gd_detail_base_url}/f_html/kjgg/P085_{issue_id}.html"

    def _infer_machine_context(self, issue_id: str) -> dict[str, str | int]:
        if issue_id in KNOWN_BACKUP_MACHINE_ISSUES:
            return dict(KNOWN_BACKUP_MACHINE_ISSUES[issue_id])
        return {
            "machine_set_id": DEFAULT_MACHINE_SET_ID,
            "source": "official-flow/default-main-machine",
            "note": "公开开奖流程只随机抽取摇奖球，默认使用正式摇奖机组",
        }

    def get_latest_issue(self) -> str | None:
        response = self.session.get(self._latest_url(), timeout=self.timeout)
        response.raise_for_status()
        response.encoding = self.encoding
        soup = BeautifulSoup(response.text, "html.parser")
        end_input = soup.find("input", id="end")
        return end_input.get("value") if end_input else None

    def fetch_front_order_map(self) -> dict[str, tuple[int | None, ...]]:
        response = self.session.get(self._outball_url(), timeout=self.timeout * 2)
        response.raise_for_status()
        response.encoding = self.encoding
        soup = BeautifulSoup(response.text, "html.parser")

        order_map: dict[str, tuple[int | None, ...]] = {}
        for row in soup.find_all("tr"):
            cells = row.find_all("td")
            if len(cells) < 7:
                continue
            try:
                issue_id = cells[0].get_text(strip=True)
                values = [int(cells[index].get_text(strip=True)) for index in range(2, 7)]
            except ValueError:
                continue
            if issue_id and len(values) == 5:
                order_map[issue_id] = tuple(values)
        return order_map

    def _parse_gd_detail_metadata(
        self,
        issue_id: str,
        html: str,
    ) -> dict[str, Any] | None:
        soup = BeautifulSoup(html, "html.parser")
        container = soup.select_one("div.LotteryCon")

        front_order: tuple[int, ...] = ()
        back_order: tuple[int, ...] = ()
        front_sorted: tuple[int, ...] = ()
        back_sorted: tuple[int, ...] = ()
        ball_set_id: int | None = None
        machine_set_id: int | None = None
        machine_model: str | None = None
        machine_id: str | None = None
        sales_amount: float | None = None
        pool_amount: float | None = None
        prize_rule_mode: str | None = None
        prize_level_count: int | None = None
        prize_basic_payouts: dict[str, float] = {}
        prize_basic_counts: dict[str, int] = {}
        prize_additional_payouts: dict[str, float] = {}
        prize_additional_counts: dict[str, int] = {}

        if container is not None:
            for paragraph in container.select("p"):
                text = paragraph.get_text(" ", strip=True)
                if not text:
                    continue
                if "本期全国销售金额" in text:
                    matched = re.search(r"([\d,]+(?:\.\d+)?)\s*元", text)
                    if matched:
                        sales_amount = self._parse_money(matched.group(1))
                elif "滚入下期奖池" in text:
                    matched = re.search(r"([\d,]+(?:\.\d+)?)\s*元", text)
                    if matched:
                        pool_amount = self._parse_money(matched.group(1))
                elif "本期使用第" in text and "套摇奖球" in text:
                    matched = re.search(r"本期使用第\s*(\d+)\s*套摇奖球", text)
                    if matched:
                        ball_set_id = int(matched.group(1))
                elif "摇奖机" in text:
                    matched = re.search(r"(?:使用)?第\s*(\d+)\s*套摇奖机", text)
                    if matched:
                        machine_set_id = int(matched.group(1))
                    if "维纳斯" in text:
                        machine_model = "维纳斯"
                    machine_id = text

            if machine_model is None:
                page_text = container.get_text(" ", strip=True)
                if "维纳斯" in page_text:
                    machine_model = "维纳斯"

            cells = [item.get_text(" ", strip=True) for item in container.select("div.dlt_Lottery ul li")]
            for index, cell_text in enumerate(cells):
                if cell_text == "本期出球顺序：" and index + 2 < len(cells):
                    try:
                        front_order = tuple(int(part) for part in cells[index + 1].split())
                        back_order = tuple(int(part) for part in cells[index + 2].split())
                    except ValueError:
                        front_order = ()
                        back_order = ()
                if cell_text == "本期开奖码：" and index + 2 < len(cells):
                    try:
                        front_sorted = tuple(sorted(int(part) for part in cells[index + 1].split()))
                        back_sorted = tuple(sorted(int(part) for part in cells[index + 2].split()))
                    except ValueError:
                        front_sorted = ()
                        back_sorted = ()
                if cell_text == "本期开奖号码：" and index + 2 < len(cells):
                    try:
                        front_sorted = tuple(sorted(int(part) for part in cells[index + 1].split()))
                        back_sorted = tuple(sorted(int(part) for part in cells[index + 2].split()))
                    except ValueError:
                        front_sorted = ()
                        back_sorted = ()

            structured_prize_info = self._parse_gd_structured_prize_info(container)
            if structured_prize_info:
                prize_rule_mode = str(structured_prize_info["prize_rule_mode"])
                prize_level_count = int(structured_prize_info["prize_level_count"])
                prize_basic_payouts = dict(structured_prize_info["prize_basic_payouts"])
                prize_basic_counts = dict(structured_prize_info["prize_basic_counts"])
                prize_additional_payouts = dict(structured_prize_info["prize_additional_payouts"])
                prize_additional_counts = dict(structured_prize_info["prize_additional_counts"])

            if front_order and front_sorted and tuple(sorted(front_order)) != front_sorted:
                return None
            if back_order and back_sorted and tuple(sorted(back_order)) != back_sorted:
                return None

        if not prize_basic_payouts:
            legacy_info = self._parse_gd_legacy_prize_info(issue_id, html)
            if legacy_info:
                prize_rule_mode = str(legacy_info["prize_rule_mode"])
                prize_level_count = int(legacy_info["prize_level_count"])
                prize_basic_payouts = dict(legacy_info["prize_basic_payouts"])
                prize_basic_counts = dict(legacy_info["prize_basic_counts"])
                prize_additional_payouts = dict(legacy_info["prize_additional_payouts"])
                prize_additional_counts = dict(legacy_info["prize_additional_counts"])
                if sales_amount is None:
                    sales_amount = legacy_info.get("sales_amount")
                if pool_amount is None:
                    pool_amount = legacy_info.get("pool_amount")

        if (
            not front_order
            and not back_order
            and ball_set_id is None
            and sales_amount is None
            and pool_amount is None
            and not prize_basic_payouts
        ):
            return None

        return {
            "issue_id": issue_id,
            "front_order": front_order,
            "back_order": back_order,
            "ball_set_id": ball_set_id,
            "machine_set_id": machine_set_id,
            "machine_model": machine_model,
            "machine_id": machine_id,
            "sales_amount": sales_amount,
            "pool_amount": pool_amount,
            "prize_rule_mode": prize_rule_mode,
            "prize_level_count": prize_level_count,
            "prize_basic_payouts": prize_basic_payouts,
            "prize_basic_counts": prize_basic_counts,
            "prize_additional_payouts": prize_additional_payouts,
            "prize_additional_counts": prize_additional_counts,
        }

    def _normalize_prize_name(self, value: str) -> str | None:
        text = str(value).strip()
        for name in ("一等奖", "二等奖", "三等奖", "四等奖", "五等奖", "六等奖", "七等奖", "八等奖", "九等奖"):
            if name in text:
                return name
        return None

    def _prize_rule_mode_from_level_count(self, level_count: int) -> str:
        if level_count >= 9:
            return "tier9"
        if level_count == 8:
            return "tier8"
        if level_count == 7:
            return "tier7"
        return "tier6"

    def _parse_gd_structured_prize_info(
        self,
        container: BeautifulSoup,
    ) -> dict[str, Any] | None:
        basic_payouts: dict[str, float] = {}
        basic_counts: dict[str, int] = {}
        additional_payouts: dict[str, float] = {}
        additional_counts: dict[str, int] = {}
        level_name_to_id = {
            "一等奖": "1",
            "二等奖": "2",
            "三等奖": "3",
            "四等奖": "4",
            "五等奖": "5",
            "六等奖": "6",
            "七等奖": "7",
            "八等奖": "8",
            "九等奖": "9",
        }

        for prize_row in container.select("div.dlt_LotteryQk ul"):
            values = [li.get_text(" ", strip=True) for li in prize_row.select("li")]
            if not values:
                continue
            prize_name = self._normalize_prize_name(values[0])
            if not prize_name:
                continue
            prize_id = level_name_to_id[prize_name]
            if len(values) >= 7:
                basic_count = self._parse_int_text(values[1])
                basic_payout = self._parse_money(values[2])
                additional_count = self._parse_int_text(values[4])
                additional_payout = self._parse_money(values[5])
                if basic_count is not None:
                    basic_counts[prize_id] = int(basic_count)
                if basic_payout is not None:
                    basic_payouts[prize_id] = float(basic_payout)
                if additional_count is not None:
                    additional_counts[prize_id] = int(additional_count)
                if additional_payout is not None:
                    additional_payouts[prize_id] = float(additional_payout)
            elif len(values) >= 4:
                basic_count = self._parse_int_text(values[1])
                basic_payout = self._parse_money(values[2])
                if basic_count is not None:
                    basic_counts[prize_id] = int(basic_count)
                if basic_payout is not None:
                    basic_payouts[prize_id] = float(basic_payout)

        if not basic_payouts:
            return None

        level_count = len(basic_payouts)
        return {
            "prize_rule_mode": self._prize_rule_mode_from_level_count(level_count),
            "prize_level_count": level_count,
            "prize_basic_payouts": basic_payouts,
            "prize_basic_counts": basic_counts,
            "prize_additional_payouts": additional_payouts,
            "prize_additional_counts": additional_counts,
        }

    def _parse_gd_legacy_prize_info(
        self,
        issue_id: str,
        html: str,
    ) -> dict[str, Any] | None:
        text = BeautifulSoup(html, "html.parser").get_text(" ", strip=True).replace("\xa0", " ")
        text = re.sub(r"\s+", " ", text)
        basic_markers = ("超级大乐透中奖情况", "体彩大乐透中奖情况")
        add_markers = ("超级大乐透(追加)中奖情况", "体彩大乐透(追加)中奖情况")
        sales_markers = ("全国销售量(超级大乐透)：", "全国销售量(体彩大乐透)：")

        basic_marker = next((item for item in basic_markers if item in text), None)
        if basic_marker is None:
            return None

        pool_marker = "滚入"

        basic_section = text.split(basic_marker, 1)[1]
        add_section = ""
        add_marker = next((item for item in add_markers if item in basic_section), None)
        if add_marker is not None:
            basic_section, add_section = basic_section.split(add_marker, 1)
        sales_marker = next((item for item in sales_markers if item in add_section), None)
        if sales_marker is not None:
            add_section = add_section.split(sales_marker, 1)[0]

        level_name_to_id = {
            "一等奖": "1",
            "二等奖": "2",
            "三等奖": "3",
            "四等奖": "4",
            "五等奖": "5",
            "六等奖": "6",
            "七等奖": "7",
            "八等奖": "8",
            "九等奖": "9",
        }
        basic_payouts: dict[str, float] = {}
        basic_counts: dict[str, int] = {}
        additional_payouts: dict[str, float] = {}
        additional_counts: dict[str, int] = {}

        for prize_name, prize_id in level_name_to_id.items():
            basic_match = re.search(
                rf"{prize_name}\s+([\d,.-]+)\s+([\d,]+)\s+[\d,]+\s+([\d,.-]+)",
                basic_section,
            )
            if basic_match:
                count_value = self._parse_int_text(basic_match.group(2))
                payout_value = self._parse_money(basic_match.group(3))
                if count_value is not None:
                    basic_counts[prize_id] = int(count_value)
                if payout_value is not None:
                    basic_payouts[prize_id] = float(payout_value)

            add_match = re.search(
                rf"{prize_name}\(追加\)\s+([\d,.-]+)\s+([\d,]+)\s+[\d,]+\s+([\d,.-]+)",
                add_section,
            )
            if add_match:
                count_value = self._parse_int_text(add_match.group(2))
                payout_value = self._parse_money(add_match.group(3))
                if count_value is not None:
                    additional_counts[prize_id] = int(count_value)
                if payout_value is not None:
                    additional_payouts[prize_id] = float(payout_value)

        if not basic_payouts:
            return None

        sales_amount = None
        pool_amount = None
        sales_match = re.search(r"全国销售量\((?:超级|体彩)大乐透\)：([\d,]+(?:\.\d+)?)元", text)
        if sales_match:
            sales_amount = self._parse_money(sales_match.group(1))
        pool_match = re.search(rf"{pool_marker}\d+期奖池金额为([\d,]+(?:\.\d+)?)", text)
        if pool_match:
            pool_amount = self._parse_money(pool_match.group(1))

        level_count = len(basic_payouts)
        return {
            "issue_id": issue_id,
            "prize_rule_mode": self._prize_rule_mode_from_level_count(level_count),
            "prize_level_count": level_count,
            "prize_basic_payouts": basic_payouts,
            "prize_basic_counts": basic_counts,
            "prize_additional_payouts": additional_payouts,
            "prize_additional_counts": additional_counts,
            "sales_amount": sales_amount,
            "pool_amount": pool_amount,
        }

    def _fetch_gd_detail_metadata_once(self, issue_id: str) -> dict[str, Any] | None:
        try:
            detail_url = self._gd_detail_url(issue_id)
            response = requests.get(
                detail_url,
                timeout=self.timeout,
                verify=self.session.verify,
                headers=self.request_headers,
            )
            response.raise_for_status()
            response.encoding = "utf-8"
            parsed = self._parse_gd_detail_metadata(issue_id, response.text)
            if not parsed:
                return None
            parsed["detail_url"] = detail_url
            parsed["detail_source"] = "gdlottery/detail"
            return parsed
        except Exception as exc:
            logger.warning("gd detail fetch failed for issue %s: %s", issue_id, exc)
            return None

    def fetch_bulk_gd_detail_metadata(
        self,
        issue_ids: list[str],
        max_workers: int | None = None,
    ) -> dict[str, dict[str, Any] | None]:
        deduped_issue_ids = list(dict.fromkeys(issue_ids))
        if not deduped_issue_ids:
            return {}

        configured_workers = int(
            max_workers
            or self.config.get("crawler.max_workers", self.config.get("system.suggested_crawl_workers", 8))
        )
        worker_count = max(1, min(configured_workers, len(deduped_issue_ids)))
        results: dict[str, dict[str, Any] | None] = {}

        with ThreadPoolExecutor(max_workers=worker_count) as executor:
            future_map = {
                executor.submit(self._fetch_gd_detail_metadata_once, issue_id): issue_id
                for issue_id in deduped_issue_ids
            }
            for future in as_completed(future_map):
                issue_id = future_map[future]
                try:
                    results[issue_id] = future.result()
                except Exception:
                    logger.exception("bulk gd detail fetch crashed for issue %s", issue_id)
                    results[issue_id] = None

        return results

    def fetch_history(
        self,
        start_issue: str = "1",
        end_issue: str | None = None,
        enrich_secondary_order: bool = False,
        enrich_gd_detail: bool = False,
    ) -> list[RawDraw]:
        final_issue = end_issue or self.get_latest_issue()
        if not final_issue:
            raise RuntimeError("could not determine latest issue")

        history_response = self.session.get(
            self._history_url(start_issue, final_issue),
            timeout=self.timeout,
        )
        history_response.raise_for_status()
        history_response.encoding = self.encoding
        order_map = self.fetch_front_order_map()

        soup = BeautifulSoup(history_response.text, "html.parser")
        tbody = soup.find("tbody", id="tdata")
        if tbody is None:
            raise RuntimeError("history page missing tbody#tdata")

        draws: list[RawDraw] = []
        for row in tbody.find_all("tr"):
            parsed = self._parse_history_row(row, order_map)
            if parsed:
                draws.append(parsed)
        draws.sort(key=lambda item: int(item.issue_id))

        if enrich_gd_detail:
            gd_detail_map = self.fetch_bulk_gd_detail_metadata([draw.issue_id for draw in draws])
            for draw in draws:
                gd_detail = gd_detail_map.get(draw.issue_id)
                if not gd_detail:
                    draw.ext_tags["gd_detail_status"] = "miss"
                    continue

                if gd_detail.get("sales_amount") is not None:
                    draw.sales_amount = float(gd_detail["sales_amount"])
                if gd_detail.get("pool_amount") is not None:
                    draw.pool_amount = float(gd_detail["pool_amount"])
                if gd_detail.get("ball_set_id") is not None:
                    draw.ball_set_id = int(gd_detail["ball_set_id"])
                if gd_detail.get("machine_set_id") is not None:
                    draw.machine_set_id = int(gd_detail["machine_set_id"])
                    draw.ext_tags["machine_set_source"] = gd_detail.get("detail_source", "gdlottery/detail")
                if gd_detail.get("machine_model") not in (None, ""):
                    draw.machine_model = str(gd_detail["machine_model"]).strip()
                    draw.ext_tags["machine_model_source"] = gd_detail.get("detail_source", "gdlottery/detail")
                if gd_detail.get("machine_id") not in (None, ""):
                    draw.machine_id = str(gd_detail["machine_id"]).strip()
                if gd_detail.get("prize_rule_mode") not in (None, ""):
                    draw.prize_rule_mode = str(gd_detail["prize_rule_mode"]).strip()
                if gd_detail.get("prize_level_count") is not None:
                    draw.prize_level_count = int(gd_detail["prize_level_count"])
                draw.prize_basic_payouts = {
                    str(key): float(value)
                    for key, value in (gd_detail.get("prize_basic_payouts") or {}).items()
                }
                draw.prize_basic_counts = {
                    str(key): int(value)
                    for key, value in (gd_detail.get("prize_basic_counts") or {}).items()
                }
                draw.prize_additional_payouts = {
                    str(key): float(value)
                    for key, value in (gd_detail.get("prize_additional_payouts") or {}).items()
                }
                draw.prize_additional_counts = {
                    str(key): int(value)
                    for key, value in (gd_detail.get("prize_additional_counts") or {}).items()
                }

                gd_front_order = tuple(int(value) for value in gd_detail.get("front_order", ()) if value is not None)
                gd_back_order = tuple(int(value) for value in gd_detail.get("back_order", ()) if value is not None)
                if len(gd_front_order) == 5:
                    draw.front_order = gd_front_order
                    draw.has_true_front_order = True
                if len(gd_back_order) == 2:
                    draw.back_order = gd_back_order
                    draw.has_true_back_order = True
                draw.has_true_order = draw.has_true_front_order or draw.has_true_back_order
                if draw.has_true_order:
                    draw.order_verified = True
                    draw.order_source = gd_detail.get("detail_source", draw.order_source)

                draw.ext_tags["gd_detail_status"] = "hit"
                draw.ext_tags["gd_detail_url"] = gd_detail.get("detail_url")

        if enrich_secondary_order:
            for draw in draws:
                enriched = self.fetch_secondary_full_order(draw.issue_id)
                if not enriched:
                    continue
                draw.front_order = enriched["front_order"]
                draw.back_order = enriched["back_order"]
                draw.has_true_front_order = True
                draw.has_true_back_order = True
                draw.has_true_order = True
                draw.order_verified = True
                draw.order_source = enriched["order_source"]
                draw.ext_tags["secondary_order_url"] = enriched["detail_url"]

        for draw in draws:
            if not draw.machine_model:
                draw.machine_model = DEFAULT_MACHINE_MODEL
                draw.ext_tags["machine_model_source"] = "official-model/default"
            if draw.machine_set_id is None:
                machine_context = self._infer_machine_context(draw.issue_id)
                draw.machine_set_id = int(machine_context["machine_set_id"])
                draw.ext_tags["machine_set_source"] = str(machine_context["source"])
                draw.ext_tags["machine_set_note"] = str(machine_context["note"])

        logger.info("fetched %s draws from 500.com", len(draws))
        return draws

    def _parse_history_row(self, row: Any, order_map: dict[str, tuple[int | None, ...]]) -> RawDraw | None:
        cells = row.find_all("td")
        if len(cells) < 15:
            return None

        try:
            issue_id = cells[0].get_text(strip=True)
            front_sorted = tuple(int(cells[index].get_text(strip=True)) for index in range(1, 6))
            back_sorted = tuple(int(cells[index].get_text(strip=True)) for index in range(6, 8))
            draw_date = cells[14].get_text(strip=True)
            pool_amount = self._parse_money(cells[8].get_text(strip=True))
            sales_amount = self._parse_money(cells[13].get_text(strip=True))
        except ValueError:
            return None

        front_order = order_map.get(issue_id, (None, None, None, None, None))
        has_true_front_order = all(value is not None for value in front_order)
        order_source = "500.com/outball/front_only" if has_true_front_order else "500.com/history_only"

        draw = RawDraw(
            issue_id=issue_id,
            draw_date=self._normalize_date(draw_date),
            front_sorted=front_sorted,
            back_sorted=back_sorted,
            front_order=front_order,
            back_order=(None, None),
            has_true_front_order=has_true_front_order,
            has_true_back_order=False,
            has_true_order=has_true_front_order,
            order_source=order_source,
            order_verified=False,
            pool_amount=pool_amount,
            sales_amount=sales_amount,
            source_url=self._history_url(issue_id, issue_id),
            crawl_time=datetime.now().isoformat(timespec="seconds"),
            crawl_status="success",
            parser_version=self.parser_version,
            raw_payload=json.dumps({"row_html": str(row)}, ensure_ascii=False),
        )
        validation = self.validator.validate(draw)
        draw.has_true_front_order = validation.has_true_front_order
        draw.has_true_back_order = validation.has_true_back_order
        draw.has_true_order = validation.has_true_order
        draw.order_verified = validation.order_verified
        draw.ext_tags = {"validation_errors": validation.errors}
        return draw

    def _extract_full_order_from_text(self, text: str) -> dict[str, Any] | None:
        open_marker = "\u5f00\u5956\u53f7\u7801"
        order_marker = "\u51fa\u7403\u987a\u5e8f"
        start = text.find(open_marker)
        if start < 0:
            return None

        snippet = text[start : start + 300]
        pattern = re.compile(
            re.escape(open_marker)
            + r"\s*((?:\d{2}\s+){6}\d{2})\s+"
            + re.escape(order_marker)
            + r"\s*((?:\d{2}\s+){6}\d{2})"
        )
        matched = pattern.search(snippet)
        if not matched:
            return None

        open_values = tuple(int(part) for part in matched.group(1).split())
        ordered_values = tuple(int(part) for part in matched.group(2).split())
        if len(open_values) != 7 or len(ordered_values) != 7:
            return None
        if tuple(sorted(ordered_values[:5])) != tuple(sorted(open_values[:5])):
            return None
        if tuple(sorted(ordered_values[5:])) != tuple(sorted(open_values[5:])):
            return None

        return {
            "front_order": ordered_values[:5],
            "back_order": ordered_values[5:7],
        }

    def fetch_500_detail_full_order(self, issue_id: str) -> dict[str, Any] | None:
        try:
            detail_url = self._detail_url(issue_id)
            response = self.session.get(detail_url, timeout=self.timeout)
            response.raise_for_status()
            response.encoding = "utf-8"
            text = BeautifulSoup(response.text, "html.parser").get_text(" ", strip=True)
            extracted = self._extract_full_order_from_text(text)
            if not extracted:
                return None
            return {
                "front_order": extracted["front_order"],
                "back_order": extracted["back_order"],
                "detail_url": detail_url,
                "order_source": "500.com/detail/full",
            }
        except Exception as exc:
            logger.warning("500 detail full-order fetch failed for issue %s: %s", issue_id, exc)
            return None

    def _fetch_500_detail_full_order_once(self, issue_id: str) -> dict[str, Any] | None:
        try:
            detail_url = self._detail_url(issue_id)
            response = requests.get(
                detail_url,
                timeout=self.timeout,
                verify=self.session.verify,
                headers=self.request_headers,
            )
            response.raise_for_status()
            response.encoding = "utf-8"
            text = BeautifulSoup(response.text, "html.parser").get_text(" ", strip=True)
            extracted = self._extract_full_order_from_text(text)
            if not extracted:
                return None
            return {
                "front_order": extracted["front_order"],
                "back_order": extracted["back_order"],
                "detail_url": detail_url,
                "order_source": "500.com/detail/full",
            }
        except Exception as exc:
            logger.warning("500 detail full-order fetch failed for issue %s: %s", issue_id, exc)
            return None

    def fetch_bulk_500_detail_full_orders(
        self,
        issue_ids: list[str],
        max_workers: int | None = None,
    ) -> dict[str, dict[str, Any] | None]:
        deduped_issue_ids = list(dict.fromkeys(issue_ids))
        if not deduped_issue_ids:
            return {}

        configured_workers = int(
            max_workers
            or self.config.get("crawler.max_workers", self.config.get("system.suggested_crawl_workers", 8))
        )
        worker_count = max(1, min(configured_workers, len(deduped_issue_ids)))
        results: dict[str, dict[str, Any] | None] = {}

        with ThreadPoolExecutor(max_workers=worker_count) as executor:
            future_map = {
                executor.submit(self._fetch_500_detail_full_order_once, issue_id): issue_id
                for issue_id in deduped_issue_ids
            }
            for future in as_completed(future_map):
                issue_id = future_map[future]
                try:
                    results[issue_id] = future.result()
                except Exception:
                    logger.exception("bulk 500 detail fetch crashed for issue %s", issue_id)
                    results[issue_id] = None

        return results

    def fetch_js_lottery_full_order(self, issue_id: str) -> dict[str, Any] | None:
        try:
            list_response = self.session.get(
                f"{self.secondary_base_url}/Lottery/_ListData",
                params={"keyword": issue_id, "itemType": "lo"},
                timeout=self.timeout,
            )
            list_response.raise_for_status()
            soup = BeautifulSoup(list_response.text, "html.parser")
            detail_href = None
            for row in soup.find_all("tr"):
                cells = row.find_all("td")
                if len(cells) < 4:
                    continue
                issue_text = cells[1].get_text(strip=True)
                if issue_text == issue_id:
                    link = row.find("a", href=True)
                    detail_href = link["href"] if link else None
                    break
            if not detail_href:
                return None

            detail_url = f"{self.secondary_base_url}{detail_href}"
            detail_response = self.session.get(detail_url, timeout=self.timeout)
            detail_response.raise_for_status()
            detail_response.encoding = "utf-8"
            text = BeautifulSoup(detail_response.text, "html.parser").get_text(" ", strip=True)
            marker = "\u672c\u671f\u51fa\u7403\u987a\u5e8f\uff1a"
            end_marker = "\u672c\u671f\u5f00\u5956\u53f7\u7801"
            if marker not in text:
                return None
            snippet = text.split(marker, 1)[1].split(end_marker, 1)[0].strip()
            values = [int(part) for part in snippet.split() if part.isdigit()]
            if len(values) != 7:
                return None
            return {
                "front_order": tuple(values[:5]),
                "back_order": tuple(values[5:7]),
                "detail_url": detail_url,
                "order_source": "500.com/front + js-lottery/full",
            }
        except Exception as exc:
            logger.warning("js-lottery full-order fetch failed for issue %s: %s", issue_id, exc)
            return None

    def fetch_secondary_full_order(self, issue_id: str) -> dict[str, Any] | None:
        for fetcher in (self.fetch_500_detail_full_order, self.fetch_js_lottery_full_order):
            enriched = fetcher(issue_id)
            if enriched:
                return enriched
        return None

    def fetch_and_export(
        self,
        start_issue: str = "1",
        end_issue: str | None = None,
        enrich_secondary_order: bool = False,
        enrich_gd_detail: bool = False,
    ) -> dict[str, Any]:
        started_at = datetime.now().isoformat(timespec="seconds")
        draws = self.fetch_history(
            start_issue=start_issue,
            end_issue=end_issue,
            enrich_secondary_order=enrich_secondary_order,
            enrich_gd_detail=enrich_gd_detail,
        )
        clean_draws = self.cleaner.clean_draws(draws)
        finished_at = datetime.now().isoformat(timespec="seconds")

        self.paths.ensure_dirs()
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        raw_json_path = self.paths.raw_dir / f"dlt_raw_{stamp}.json"
        clean_json_path = self.paths.raw_dir / f"dlt_clean_{stamp}.json"
        clean_csv_path = self.paths.raw_dir / f"dlt_clean_{stamp}.csv"

        raw_payload = [
            {
                "issue_id": draw.issue_id,
                "draw_date": draw.draw_date,
                "front_sorted": list(draw.front_sorted),
                "back_sorted": list(draw.back_sorted),
                "front_order": list(draw.front_order),
                "back_order": list(draw.back_order),
                "has_true_front_order": draw.has_true_front_order,
                "has_true_back_order": draw.has_true_back_order,
                "has_true_order": draw.has_true_order,
                "order_source": draw.order_source,
                "order_verified": draw.order_verified,
                "pool_amount": draw.pool_amount,
                "sales_amount": draw.sales_amount,
                "ball_set_id": draw.ball_set_id,
                "machine_set_id": draw.machine_set_id,
                "machine_model": draw.machine_model,
                "machine_id": draw.machine_id,
                "prize_rule_mode": draw.prize_rule_mode,
                "prize_level_count": draw.prize_level_count,
                "prize_basic_payouts": draw.prize_basic_payouts,
                "prize_basic_counts": draw.prize_basic_counts,
                "prize_additional_payouts": draw.prize_additional_payouts,
                "prize_additional_counts": draw.prize_additional_counts,
                "source_url": draw.source_url,
                "crawl_time": draw.crawl_time,
                "crawl_status": draw.crawl_status,
                "parser_version": draw.parser_version,
                "ext_tags": draw.ext_tags,
            }
            for draw in draws
        ]
        clean_payload = [
            {
                "issue_id": draw.issue_id,
                "draw_date": draw.draw_date,
                "front_sorted": list(draw.front_sorted),
                "back_sorted": list(draw.back_sorted),
                "front_order": list(draw.front_order),
                "back_order": list(draw.back_order),
                "has_true_front_order": draw.has_true_front_order,
                "has_true_back_order": draw.has_true_back_order,
                "has_true_order": draw.has_true_order,
                "order_source": draw.order_source,
                "order_verified": draw.order_verified,
                "pool_amount": draw.pool_amount,
                "sales_amount": draw.sales_amount,
                "ball_set_id": draw.ball_set_id,
                "machine_set_id": draw.machine_set_id,
                "machine_model": draw.machine_model,
                "machine_id": draw.machine_id,
                "prize_rule_mode": draw.prize_rule_mode,
                "prize_level_count": draw.prize_level_count,
                "prize_basic_payouts": draw.prize_basic_payouts,
                "prize_basic_counts": draw.prize_basic_counts,
                "prize_additional_payouts": draw.prize_additional_payouts,
                "prize_additional_counts": draw.prize_additional_counts,
                "source_url": draw.source_url,
                "rule_version": draw.rule_version,
                "validation_errors": list(draw.validation_errors),
            }
            for draw in clean_draws
        ]

        raw_json_path.write_text(json.dumps(raw_payload, ensure_ascii=False, indent=2), encoding="utf-8")
        clean_json_path.write_text(json.dumps(clean_payload, ensure_ascii=False, indent=2), encoding="utf-8")

        import csv
        with clean_csv_path.open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=[
                    "issue_id",
                    "draw_date",
                    "front_sorted",
                    "back_sorted",
                    "front_order",
                    "back_order",
                    "has_true_front_order",
                    "has_true_back_order",
                    "has_true_order",
                    "order_source",
                    "order_verified",
                    "pool_amount",
                    "sales_amount",
                    "ball_set_id",
                    "machine_set_id",
                    "machine_model",
                    "machine_id",
                    "prize_rule_mode",
                    "prize_level_count",
                    "prize_basic_payouts",
                    "prize_basic_counts",
                    "prize_additional_payouts",
                    "prize_additional_counts",
                    "source_url",
                    "rule_version",
                    "validation_errors",
                ],
            )
            writer.writeheader()
            for row in clean_payload:
                writer.writerow({
                    **row,
                    "front_sorted": " ".join(f"{int(v):02d}" for v in row["front_sorted"]),
                    "back_sorted": " ".join(f"{int(v):02d}" for v in row["back_sorted"]),
                    "front_order": " ".join(f"{int(v):02d}" for v in row["front_order"]),
                    "back_order": " ".join(f"{int(v):02d}" for v in row["back_order"]),
                    "prize_basic_payouts": json.dumps(row["prize_basic_payouts"], ensure_ascii=False),
                    "prize_basic_counts": json.dumps(row["prize_basic_counts"], ensure_ascii=False),
                    "prize_additional_payouts": json.dumps(row["prize_additional_payouts"], ensure_ascii=False),
                    "prize_additional_counts": json.dumps(row["prize_additional_counts"], ensure_ascii=False),
                    "validation_errors": " | ".join(row["validation_errors"]),
                })

        summary = {
            "run_id": f"crawl_export_{stamp}",
            "started_at": started_at,
            "finished_at": finished_at,
            "draw_count": len(draws),
            "success_count": len(clean_draws),
            "failure_count": max(len(draws) - len(clean_draws), 0),
            "order_count": sum(1 for draw in clean_draws if draw.has_true_order),
            "back_order_count": sum(1 for draw in clean_draws if draw.has_true_back_order),
            "ball_set_count": sum(1 for draw in clean_draws if draw.ball_set_id is not None),
            "machine_set_count": sum(1 for draw in clean_draws if draw.machine_set_id is not None),
            "machine_model_count": sum(1 for draw in clean_draws if draw.machine_model),
            "machine_count": sum(1 for draw in clean_draws if draw.machine_id),
            "prize_rule_count": sum(1 for draw in clean_draws if draw.prize_rule_mode),
            "prize_basic_payout_count": sum(1 for draw in clean_draws if draw.prize_basic_payouts),
            "latest_issue": clean_draws[-1].issue_id if clean_draws else None,
            "raw_json_path": str(raw_json_path),
            "clean_json_path": str(clean_json_path),
            "clean_csv_path": str(clean_csv_path),
        }
        return summary

    def _parse_money(self, value: str) -> float | None:
        text = str(value).replace(",", "").strip()
        if not text or text in {"-", "--", "---"}:
            return None
        matched = re.search(r"(\d+(?:\.\d+)?)", text)
        if matched:
            text = matched.group(1)
        try:
            return float(text)
        except ValueError:
            return None

    def _parse_int_text(self, value: str) -> int | None:
        cleaned = str(value).replace(",", "").replace("注", "").strip()
        if not cleaned or cleaned in {"-", "--", "---"}:
            return None
        try:
            return int(cleaned)
        except ValueError:
            return None

    def _normalize_date(self, value: str) -> str:
        for separator in ("-", "/", "."):
            if separator in value:
                parts = value.split(separator)
                if len(parts) == 3:
                    year, month, day = parts
                    return f"{int(year):04d}-{int(month):02d}-{int(day):02d}"
        if len(value) == 8 and value.isdigit():
            return f"{value[:4]}-{value[4:6]}-{value[6:8]}"
        return value


