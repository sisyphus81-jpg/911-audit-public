from __future__ import annotations

import json
import os
import socket
import subprocess
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

import requests

from src.utils import AppConfig, PathManager


class MobileConsoleService:
    def __init__(self, root_dir: Path):
        self.root_dir = Path(root_dir)
        self.config = AppConfig(self.root_dir)
        self.paths = PathManager(self.config)
        self.paths.ensure_dirs()
        self.console_dir = self.paths.data_dir / "mobile_console"
        self.session_dir = self.console_dir / "sessions"
        self.session_dir.mkdir(parents=True, exist_ok=True)
        self.access_key = str(
            os.getenv("MOBILE_CONSOLE_ACCESS_KEY") or self.config.get("mobile_console.access_key", "")
        ).strip()
        self.openai_key = str(os.getenv("OPENAI_API_KEY") or "").strip()
        self.openai_model = str(self.config.get("mobile_console.openai_model", "gpt-5-mini"))
        self.port = int(self.config.get("mobile_console.port", 8765))

    def status(self) -> dict[str, Any]:
        latest_prediction = self._read_latest_prediction()
        latest_compare = self._read_latest_compare()
        latest_sort = self._read_latest_sort_search()
        return {
            "project_name": str(self.config.get("project.name", "大乐透预测系统")),
            "chat_ready": bool(self.openai_key),
            "needs_access_key": bool(self.access_key),
            "local_urls": self._build_local_urls(),
            "latest_prediction": latest_prediction,
            "latest_compare": latest_compare,
            "latest_sort_search": latest_sort,
            "quick_actions": [
                "最新情况",
                "下一步",
                "系统状态",
                "最新预测",
                "跑30注预测",
                "最新回测",
                "跑30注回测",
                "排序搜索",
                "开发记录",
                "帮助",
            ],
        }

    def chat(
        self,
        message: str,
        session_id: str | None = None,
        openai_api_key: str | None = None,
    ) -> dict[str, Any]:
        clean_message = str(message or "").strip()
        if not clean_message:
            raise ValueError("消息不能为空")

        session_id = self._normalize_session_id(session_id)
        history = self._load_session(session_id)
        history.append(
            {
                "role": "user",
                "content": clean_message,
                "created_at": datetime.now().isoformat(timespec="seconds"),
            }
        )

        reply_text, mode = self._dispatch(clean_message, history, openai_api_key)
        history.append(
            {
                "role": "assistant",
                "content": reply_text,
                "mode": mode,
                "created_at": datetime.now().isoformat(timespec="seconds"),
            }
        )
        self._save_session(session_id, history)
        return {
            "session_id": session_id,
            "reply": reply_text,
            "mode": mode,
            "chat_ready": bool(self.openai_key),
            "created_at": datetime.now().isoformat(timespec="seconds"),
        }

    def check_access_key(self, access_key: str | None) -> None:
        if not self.access_key:
            return
        if str(access_key or "").strip() != self.access_key:
            raise PermissionError("口令不对")

    def _dispatch(
        self,
        message: str,
        history: list[dict[str, Any]],
        openai_api_key: str | None = None,
    ) -> tuple[str, str]:
        normalized = message.replace("　", " ").strip().lower()
        last_mode = self._last_assistant_mode(history[:-1])

        if "继续" in normalized:
            if "排序" in normalized:
                return self._run_sort_search(), "task_sort_search_run"
            if "回测" in normalized:
                return self._run_compare(), "task_compare_run"
            if "预测" in normalized:
                return self._run_prediction(), "task_prediction_run"
            if last_mode in {"task_sort_search_run", "local_sort_search"}:
                return self._run_sort_search(), "task_sort_search_run"
            if last_mode in {"task_compare_run", "local_compare"}:
                return self._run_compare(), "task_compare_run"
            if last_mode in {"task_prediction_run", "local_prediction"}:
                return self._run_prediction(), "task_prediction_run"
            return (
                "可以继续，但你得说清一点。\n"
                "你可以直接发：继续压排序、继续跑回测、继续跑预测。",
                "local_continue_help",
            )

        if any(word in normalized for word in ["帮助", "能做什么", "菜单", "命令"]):
            return self._help_text(), "local_help"
        if any(word in normalized for word in ["最新情况", "当前情况", "现在进展", "项目进展", "最新进展", "进展"]):
            return self._project_summary_text(), "local_project_summary"
        if "下一步" in normalized or "接下来" in normalized:
            return self._next_step_text(), "local_next_step"
        if any(word in normalized for word in ["系统状态", "机器情况", "状态", "网址", "地址"]):
            return self._status_text(), "local_status"
        if "开发记录" in normalized or "记录本" in normalized or "日志" in normalized:
            return self._devlog_text(), "local_devlog"
        if "规则书" in normalized:
            return self._rulebook_text(), "local_rulebook"
        if "排序搜索" in normalized or ("排序" in normalized and "搜索" in normalized):
            if any(word in normalized for word in ["跑", "重跑", "执行", "刷新"]):
                return self._run_sort_search(), "task_sort_search_run"
            return self._sort_search_text(), "local_sort_search"
        if "回测" in normalized:
            if any(word in normalized for word in ["跑", "重跑", "执行", "刷新"]):
                return self._run_compare(), "task_compare_run"
            return self._compare_text(), "local_compare"
        if "预测" in normalized:
            if any(word in normalized for word in ["跑", "生成", "重跑", "执行", "刷新"]):
                return self._run_prediction(), "task_prediction_run"
            return self._prediction_text(), "local_prediction"
        active_key = str(openai_api_key or self.openai_key or "").strip()
        if active_key:
            return self._ask_openai(message, history, active_key), "openai_chat"
        return (
            "这台电脑现在还没配聊天密钥，所以自由说话还没接通。"
            "\n你只要在网页里填上聊天密钥，就能直接正常说话。"
            "\n不填的话，现在还能用这些真任务：最新情况、最新预测、跑30注预测、最新回测、跑30注回测、排序搜索、开发记录。",
            "local_fallback",
        )

    def _last_assistant_mode(self, history: list[dict[str, Any]]) -> str | None:
        for item in reversed(history):
            if item.get("role") == "assistant":
                mode = str(item.get("mode") or "").strip()
                if mode:
                    return mode
        return None

    def _help_text(self) -> str:
        return (
            "我现在能直接帮你做这几件事：\n"
            "1. 发“最新情况”，我给你汇总当前主线、预测和回测。\n"
            "2. 发“最新预测”，看当前下一期 30 注整票。\n"
            "3. 发“跑30注预测”，重新生成下一期预测。\n"
            "4. 发“最新回测”，看前后区 30 注最新回测和盈亏。\n"
            "5. 发“跑30注回测”，重新跑主回测。\n"
            "6. 发“排序搜索”，看几种整票排法谁更强。\n"
            "7. 发“开发记录”，看最近开发进展。\n"
            "8. 发“下一步”，看我现在准备继续做什么。"
        )

    def _status_text(self) -> str:
        status = self.status()
        latest_prediction = status["latest_prediction"]
        latest_compare = status["latest_compare"]
        latest_sort = status["latest_sort_search"]
        lines = [
            f"项目：{status['project_name']}",
            f"自由聊天：{'已接通' if status['chat_ready'] else '未接通'}",
            f"手机可访问地址：{' / '.join(status['local_urls']) or '未识别到局域网地址'}",
        ]
        if latest_prediction:
            lines.append(
                f"最新预测：{latest_prediction['prediction_issue_id']} 期，第一注后区 {latest_prediction['top1_back']}"
            )
        if latest_compare:
            lines.append(
                f"最新回测：总盈亏 {latest_compare['total_profit']}，总回款 {latest_compare['total_revenue']}"
            )
        if latest_sort:
            lines.append(f"排序搜索：全历史当前最稳是 {latest_sort['best_all_history_name']}")
        return "\n".join(lines)

    def _prediction_text(self) -> str:
        data = self._read_latest_prediction()
        if not data:
            return "还没有找到最新预测文件。"
        lines = [
            f"预测期号：{data['prediction_issue_id']}",
            f"当前规则：{data['prize_rule_mode_text']}",
            f"整票排序：{data['ticket_strategy']}",
            f"第一注：前区 {data['top1_front']} + 后区 {data['top1_back']}",
            "前五注：",
        ]
        for ticket in data["top5_tickets"]:
            lines.append(f"{ticket['rank']}. {ticket['front']} + {ticket['back']}")
        return "\n".join(lines)

    def _compare_text(self) -> str:
        data = self._read_latest_compare()
        if not data:
            return "还没有找到最新回测文件。"
        prize_text = "，".join(f"{name}{count}张" for name, count in data["prize_counts_named"].items())
        return (
            f"最新主回测：\n"
            f"- 总成本：{data['total_cost']}\n"
            f"- 总回款：{data['total_revenue']}\n"
            f"- 总盈亏：{data['total_profit']}\n"
            f"- 收益率：{data['roi']}\n"
            f"- 总中奖张数：{data['winning_ticket_count']}\n"
            f"- 奖级分布：{prize_text}\n"
            f"- 后区总单号命中：{data['total_back_atomic_hit_count']}\n"
            f"- 后区全中覆盖期数：{data['issues_with_back_full_cover']}\n"
            f"- 前区总命中：{data['total_front_hit_count']}"
        )

    def _sort_search_text(self) -> str:
        data = self._read_latest_sort_search()
        if not data:
            return "还没有找到排序搜索结果。"
        return (
            f"排序搜索最新结论：\n"
            f"- 全历史最稳：{data['best_all_history_name']}，总盈亏 {data['best_all_history_profit']}\n"
            f"- 七奖级时期冒头：{data['best_tier7_name']}，总盈亏 {data['best_tier7_profit']}\n"
            f"- 当前默认主线：same_rank\n"
            f"- 原因：全历史 still 最稳，七奖级样本还太少。"
        )

    def _project_summary_text(self) -> str:
        prediction = self._read_latest_prediction()
        compare = self._read_latest_compare()
        sort_search = self._read_latest_sort_search()

        lines = ["当前最新情况："]
        if prediction:
            lines.append(
                f"- 下一期 {prediction['prediction_issue_id']}，当前规则 {prediction['prize_rule_mode_text']}，第一注 {prediction['top1_front']} + {prediction['top1_back']}"
            )
        if compare:
            lines.append(
                f"- 主回测总盈亏 {compare['total_profit']}，总回款 {compare['total_revenue']}，总中奖张数 {compare['winning_ticket_count']}"
            )
        if sort_search:
            lines.append(
                f"- 排序上，全历史最稳是 {sort_search['best_all_history_name']}；七奖级这段冒头的是 {sort_search['best_tier7_name']}"
            )
        lines.append("- 当前主线还是 30注整票，后区优先。")
        return "\n".join(lines)

    def _next_step_text(self) -> str:
        sort_search = self._read_latest_sort_search()
        if sort_search and sort_search["best_tier7_name"] != "same_rank":
            return (
                "我现在下一步最值钱的是继续压七奖级这段的整票排序。"
                "\n因为全历史主线还是 same_rank，但七奖级这段已经有别的排法冒头。"
                "\n你可以直接发：继续压排序。"
            )
        return (
            "我现在下一步还是继续压 30 注主线。"
            "\n你可以直接发：继续压排序、跑30注回测、跑30注预测。"
        )

    def _devlog_text(self) -> str:
        path = self.root_dir / "开发记录.txt"
        if not path.exists():
            return "还没有找到开发记录。"
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        tail = "\n".join(lines[-25:])
        return f"开发记录最近内容：\n{tail}"

    def _rulebook_text(self) -> str:
        path = self.root_dir / "规则书.txt"
        if not path.exists():
            return "还没有找到规则书。"
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        return "\n".join(lines[:40])

    def _run_prediction(self) -> str:
        self._run_python_script(self.root_dir / "scripts" / "predict_next_front_back_30.py")
        return "30注预测已经重跑完成。\n\n" + self._prediction_text()

    def _run_compare(self) -> str:
        self._run_python_script(self.root_dir / "scripts" / "run_front_back_pool30_compare.py")
        return "30注主回测已经重跑完成。\n\n" + self._compare_text()

    def _run_sort_search(self) -> str:
        self._run_python_script(self.root_dir / "scripts" / "run_front_back_sort_search.py")
        return "排序搜索已经重跑完成。\n\n" + self._sort_search_text()

    def _run_python_script(self, script_path: Path) -> None:
        result = subprocess.run(
            ["python", "-B", str(script_path)],
            cwd=str(self.root_dir),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=1800,
        )
        if result.returncode != 0:
            error_text = (result.stderr or result.stdout or "").strip()
            raise RuntimeError(error_text or f"{script_path.name} 运行失败")

    def _ask_openai(self, message: str, history: list[dict[str, Any]], api_key: str) -> str:
        prediction = self._read_latest_prediction()
        compare = self._read_latest_compare()
        sort_search = self._read_latest_sort_search()
        live_context_lines = [
            "当前项目实时情况：",
        ]
        if prediction:
            live_context_lines.append(
                f"- 下一期 {prediction['prediction_issue_id']}，当前规则 {prediction['prize_rule_mode_text']}，第一注 {prediction['top1_front']} + {prediction['top1_back']}"
            )
        if compare:
            live_context_lines.append(
                f"- 主回测总盈亏 {compare['total_profit']}，总回款 {compare['total_revenue']}，总中奖张数 {compare['winning_ticket_count']}"
            )
        if sort_search:
            live_context_lines.append(
                f"- 排序上，全历史最稳是 {sort_search['best_all_history_name']}；七奖级阶段冒头的是 {sort_search['best_tier7_name']}"
            )
        system_text = (
            "你是大乐透项目手机工作台里的助理。"
            "只用简单直白中文说话，不说英语，不堆术语。"
            "项目当前重点是前后区30注整票，后区优先。"
            "当前规则按七奖级时期在观察，但默认全历史主线 still 是 same_rank。"
            "如果用户问到能执行的任务，优先建议他直接发：最新情况、最新预测、跑30注预测、最新回测、跑30注回测、排序搜索、开发记录。"
            "如果用户是在问项目情况、判断、下一步、想法，你就直接结合实时情况正常回答，不要强行让他输固定命令。"
            "\n"
            + "\n".join(live_context_lines)
        )
        input_items = [
            {"role": "system", "content": [{"type": "input_text", "text": system_text}]},
        ]
        recent_history = history[-8:]
        for item in recent_history:
            role = "assistant" if item.get("role") == "assistant" else "user"
            input_items.append(
                {
                    "role": role,
                    "content": [{"type": "input_text", "text": str(item.get("content", ""))}],
                }
            )
        response = requests.post(
            "https://api.openai.com/v1/responses",
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            json={
                "model": self.openai_model,
                "input": input_items,
            },
            timeout=120,
        )
        response.raise_for_status()
        payload = response.json()
        output_text = str(payload.get("output_text") or "").strip()
        if output_text:
            return output_text
        texts: list[str] = []
        for item in payload.get("output", []):
            for content in item.get("content", []):
                if content.get("type") in {"output_text", "text"}:
                    texts.append(str(content.get("text", "")).strip())
        text = "\n".join(part for part in texts if part).strip()
        if not text:
            raise RuntimeError("聊天接口没返回正文")
        return text

    def _normalize_session_id(self, session_id: str | None) -> str:
        clean = str(session_id or "").strip()
        if clean:
            return clean
        return uuid.uuid4().hex

    def _load_session(self, session_id: str) -> list[dict[str, Any]]:
        path = self.session_dir / f"{session_id}.json"
        if not path.exists():
            return []
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return []

    def _save_session(self, session_id: str, history: list[dict[str, Any]]) -> None:
        path = self.session_dir / f"{session_id}.json"
        path.write_text(json.dumps(history[-200:], ensure_ascii=False, indent=2), encoding="utf-8")

    def _build_local_urls(self) -> list[str]:
        urls: list[str] = []
        seen: set[str] = set()
        for host in ["127.0.0.1", "localhost", *self._local_ipv4_addresses()]:
            url = f"http://{host}:{self.port}"
            if url not in seen:
                urls.append(url)
                seen.add(url)
        return urls

    def _local_ipv4_addresses(self) -> list[str]:
        ips: set[str] = set()
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
                sock.connect(("8.8.8.8", 80))
                ips.add(sock.getsockname()[0])
        except OSError:
            pass
        try:
            hostname = socket.gethostname()
            for ip in socket.gethostbyname_ex(hostname)[2]:
                if "." in ip and not ip.startswith("127."):
                    ips.add(ip)
        except OSError:
            pass
        return sorted(ips)

    def _read_latest_prediction(self) -> dict[str, Any] | None:
        file_path = self._latest_file(self.paths.reports_dir / "predictions", "predict_*_front_back_30.json")
        if file_path is None:
            return None
        payload = json.loads(file_path.read_text(encoding="utf-8"))
        tickets = payload.get("tickets30", [])
        top1 = tickets[0] if tickets else None
        return {
            "path": str(file_path),
            "prediction_issue_id": payload.get("prediction_issue_id"),
            "prize_rule_mode_text": self._rule_mode_text(str(payload.get("current_prize_rule_mode", ""))),
            "ticket_strategy": payload.get("ticket_ranking", {}).get("strategy", "same_rank"),
            "top1_front": self._format_numbers(top1.get("front", [])) if top1 else "-",
            "top1_back": self._format_numbers(top1.get("back", [])) if top1 else "-",
            "top5_tickets": [
                {
                    "rank": item.get("rank"),
                    "front": self._format_numbers(item.get("front", [])),
                    "back": self._format_numbers(item.get("back", [])),
                }
                for item in tickets[:5]
            ],
        }

    def _read_latest_compare(self) -> dict[str, Any] | None:
        file_path = self.paths.reports_dir / "front_back_pool_compare" / "front_back_pool30_compare_latest.json"
        if not file_path.exists():
            return None
        payload = json.loads(file_path.read_text(encoding="utf-8"))
        finance = payload.get("finance_summary", {})
        strategy = payload.get("strategy_summary", {})
        return {
            "path": str(file_path),
            "total_cost": finance.get("total_cost", 0.0),
            "total_revenue": finance.get("total_revenue", 0.0),
            "total_profit": finance.get("total_profit", 0.0),
            "roi": finance.get("roi", 0.0),
            "winning_ticket_count": finance.get("winning_ticket_count", 0),
            "prize_counts_named": finance.get("prize_counts_named", {}),
            "total_back_atomic_hit_count": strategy.get("total_back_atomic_hit_count", 0),
            "issues_with_back_full_cover": strategy.get("issues_with_back_full_cover", 0),
            "total_front_hit_count": strategy.get("total_front_hit_count", 0),
        }

    def _read_latest_sort_search(self) -> dict[str, Any] | None:
        file_path = self.paths.reports_dir / "front_back_sort_search" / "front_back_sort_search_latest.json"
        if not file_path.exists():
            return None
        payload = json.loads(file_path.read_text(encoding="utf-8"))
        variants = payload.get("variants", {})
        if not variants:
            return None

        best_all_history_name = max(
            variants,
            key=lambda name: float(variants[name].get("all_history", {}).get("total_profit", -10**18)),
        )
        best_tier7_name = max(
            variants,
            key=lambda name: float(variants[name].get("tier7_period", {}).get("total_profit", -10**18)),
        )
        return {
            "path": str(file_path),
            "best_all_history_name": best_all_history_name,
            "best_all_history_profit": variants[best_all_history_name].get("all_history", {}).get("total_profit", 0.0),
            "best_tier7_name": best_tier7_name,
            "best_tier7_profit": variants[best_tier7_name].get("tier7_period", {}).get("total_profit", 0.0),
        }

    def _latest_file(self, folder: Path, pattern: str) -> Path | None:
        files = sorted(folder.glob(pattern), key=lambda path: path.stat().st_mtime, reverse=True)
        return files[0] if files else None

    def _format_numbers(self, numbers: list[int] | tuple[int, ...]) -> str:
        return " ".join(f"{int(number):02d}" for number in numbers)

    def _rule_mode_text(self, rule_mode: str) -> str:
        mapping = {
            "tier7": "七奖级",
            "tier9": "九奖级",
            "tier8": "八奖级",
            "tier6": "六奖级",
        }
        return mapping.get(rule_mode, rule_mode or "未知")
