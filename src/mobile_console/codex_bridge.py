from __future__ import annotations

import io
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import pyperclip
from PIL import ImageGrab
from pywinauto import Desktop, mouse
from pywinauto.keyboard import send_keys

from src.utils import AppConfig


@dataclass(slots=True)
class BridgeWindowInfo:
    left: int
    top: int
    right: int
    bottom: int

    @property
    def width(self) -> int:
        return self.right - self.left

    @property
    def height(self) -> int:
        return self.bottom - self.top


class CodexWindowBridge:
    def __init__(self, root_dir: Path):
        self.root_dir = Path(root_dir)
        self.config = AppConfig(self.root_dir)
        self._lock = threading.Lock()
        self.window_title = str(self.config.get("mobile_console.bridge_window_title", "Codex"))
        self.input_x_ratio = float(self.config.get("mobile_console.bridge_input_x_ratio", 0.45))
        self.input_y_ratio = float(self.config.get("mobile_console.bridge_input_y_ratio", 0.64))
        self.crop_left_ratio = float(self.config.get("mobile_console.bridge_crop_left_ratio", 0.15))
        self.crop_top_ratio = float(self.config.get("mobile_console.bridge_crop_top_ratio", 0.03))
        self.crop_right_ratio = float(self.config.get("mobile_console.bridge_crop_right_ratio", 0.995))
        self.crop_bottom_ratio = float(self.config.get("mobile_console.bridge_crop_bottom_ratio", 0.995))
        self.read_x_ratio = float(self.config.get("mobile_console.bridge_read_x_ratio", 0.55))
        self.read_y_ratio = float(self.config.get("mobile_console.bridge_read_y_ratio", 0.35))

    def status(self) -> dict[str, object]:
        window = self._get_window()
        info = self._window_info(window)
        return {
            "connected": True,
            "window_title": self.window_title,
            "window_rect": {
                "left": info.left,
                "top": info.top,
                "right": info.right,
                "bottom": info.bottom,
                "width": info.width,
                "height": info.height,
            },
        }

    def snapshot_png(self) -> bytes:
        with self._lock:
            window = self._get_window()
            info = self._window_info(window)
            bbox = self._crop_bbox(info)
            image = ImageGrab.grab(bbox=bbox)
            buffer = io.BytesIO()
            image.save(buffer, format="PNG")
            return buffer.getvalue()

    def send_message(self, message: str, submit: bool = True) -> dict[str, object]:
        clean = str(message or "").strip()
        if not clean:
            raise ValueError("消息不能为空")

        with self._lock:
            window = self._get_window()
            info = self._window_info(window)
            self._focus_window(window)
            self._click_input(info)
            self._replace_input_text(clean)
            if submit:
                send_keys("{ENTER}", pause=0.01, with_spaces=True)
                time.sleep(0.08)
            time.sleep(0.2)

        return {
            "ok": True,
            "message": clean,
            "submit": bool(submit),
            "sent_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        }

    def clear_input(self) -> dict[str, object]:
        with self._lock:
            window = self._get_window()
            info = self._window_info(window)
            self._focus_window(window)
            self._click_input(info)
            send_keys("^a{BACKSPACE}", pause=0.01, with_spaces=True)
            time.sleep(0.08)

        return {
            "ok": True,
            "cleared_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        }

    def read_visible_text(self) -> dict[str, object]:
        with self._lock:
            window = self._get_window()
            info = self._window_info(window)
            self._focus_window(window)
            text = self._copy_visible_text(info)
            self._click_input(info)

        return {
            "ok": True,
            "text": self._clean_visible_text(text),
            "read_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        }

    def _get_window(self):
        window = Desktop(backend="uia").window(title=self.window_title)
        if not window.exists(timeout=3):
            raise RuntimeError("没找到 Codex 窗口")
        return window

    def _window_info(self, window) -> BridgeWindowInfo:
        rect = window.rectangle()
        return BridgeWindowInfo(
            left=int(rect.left),
            top=int(rect.top),
            right=int(rect.right),
            bottom=int(rect.bottom),
        )

    def _focus_window(self, window) -> None:
        try:
            if window.is_minimized():
                window.restore()
        except Exception:
            pass
        window.set_focus()
        time.sleep(0.12)

    def _click_input(self, info: BridgeWindowInfo) -> None:
        target_x = int(info.left + info.width * self.input_x_ratio)
        target_y = int(info.top + info.height * self.input_y_ratio)
        mouse.click(button="left", coords=(target_x, target_y))
        time.sleep(0.1)

    def _click_read_area(self, info: BridgeWindowInfo) -> None:
        target_x = int(info.left + info.width * self.read_x_ratio)
        target_y = int(info.top + info.height * self.read_y_ratio)
        mouse.click(button="left", coords=(target_x, target_y))
        time.sleep(0.12)

    def _crop_bbox(self, info: BridgeWindowInfo) -> tuple[int, int, int, int]:
        left = int(info.left + info.width * self.crop_left_ratio)
        top = int(info.top + info.height * self.crop_top_ratio)
        right = int(info.left + info.width * self.crop_right_ratio)
        bottom = int(info.top + info.height * self.crop_bottom_ratio)
        return (left, top, right, bottom)

    def _replace_input_text(self, text: str) -> None:
        old_clipboard = self._safe_clipboard_get()
        try:
            pyperclip.copy(text)
            time.sleep(0.08)
            send_keys("^a{BACKSPACE}", pause=0.01, with_spaces=True)
            time.sleep(0.05)
            send_keys("^v", pause=0.01, with_spaces=True)
            time.sleep(0.08)
        finally:
            self._safe_clipboard_set(old_clipboard)

    def _copy_visible_text(self, info: BridgeWindowInfo) -> str:
        old_clipboard = self._safe_clipboard_get()
        try:
            self._click_read_area(info)
            send_keys("^a", pause=0.01, with_spaces=True)
            time.sleep(0.12)
            send_keys("^c", pause=0.01, with_spaces=True)
            time.sleep(0.25)
            return self._safe_clipboard_get()
        finally:
            self._safe_clipboard_set(old_clipboard)

    def _clean_visible_text(self, text: str) -> str:
        raw_lines = [line.strip() for line in str(text or "").splitlines()]
        cleaned: list[str] = []
        skip_lines = {
            "File",
            "Edit",
            "View",
            "Window",
            "Help",
            "911",
            "Image",
            "撤销",
            "审校更改",
            "本地",
            "完全访问权限",
        }
        for line in raw_lines:
            if not line:
                continue
            if line in skip_lines:
                continue
            if line.startswith("制定大乐透预测系统规则与开发记录规"):
                continue
            cleaned.append(line)
        reply_only = self._extract_latest_reply(cleaned)
        if len(reply_only) > 80:
            reply_only = reply_only[-80:]
        return "\n".join(reply_only).strip()

    def _extract_latest_reply(self, lines: list[str]) -> list[str]:
        marker_index = -1
        for index, line in enumerate(lines):
            if line.startswith("已处理 ") or line.startswith("Working for "):
                marker_index = index
        if marker_index < 0:
            return self._strip_noise(lines[-40:])

        collected: list[str] = []
        for line in lines[marker_index + 1 :]:
            if self._is_end_boundary(line):
                break
            collected.append(line)
        return self._strip_noise(collected)

    def _is_end_boundary(self, line: str) -> bool:
        text = str(line or "").strip()
        if not text:
            return False
        if text.startswith("已处理 ") or text.startswith("Working for "):
            return True
        if len(text) == 5 and text[2] == ":" and text[:2].isdigit() and text[3:].isdigit():
            return True
        return False

    def _strip_noise(self, lines: list[str]) -> list[str]:
        blocks: list[list[str]] = []
        current: list[str] = []
        for line in lines:
            text = str(line or "").strip()
            if not text:
                continue
            if self._is_noise_line(text):
                if current:
                    blocks.append(current)
                    current = []
                continue
            current.append(text)
        if current:
            blocks.append(current)
        for block in reversed(blocks):
            if any(self._is_human_reply_line(line) for line in block):
                return block
        return blocks[-1] if blocks else []

    def _is_noise_line(self, text: str) -> bool:
        if text.startswith("正在运行命令"):
            return True
        if text.startswith("已运行 "):
            return True
        if text.startswith("Ran "):
            return True
        if text.startswith("Reconnecting"):
            return True
        if text.startswith("Created "):
            return True
        if text.startswith("Edited "):
            return True
        if text.startswith("Deleted "):
            return True
        if text.startswith("$ "):
            return True
        if text.startswith("@'"):
            return True
        if text.startswith("import "):
            return True
        if text.startswith("print("):
            return True
        if text == "GPT-5.4":
            return True
        if text in {"超高", "高", "中", "低", "审核", "更改", "审核更改"}:
            return True
        if text.endswith("个文件已更改"):
            return True
        if text.startswith("+") and text[1:].isdigit():
            return True
        if text.startswith("-") and text[1:].isdigit():
            return True
        return False

    def _is_human_reply_line(self, text: str) -> bool:
        if not any("\u4e00" <= ch <= "\u9fff" for ch in text):
            return False
        if text.startswith("http://") or text.startswith("https://"):
            return False
        if text.startswith("E:\\") or text.startswith("C:\\"):
            return False
        if text.startswith("src/") or text.startswith("scripts/") or text.startswith("config/"):
            return False
        if text.startswith("def ") or text.startswith("class "):
            return False
        return True

    def _safe_clipboard_get(self) -> str:
        try:
            return pyperclip.paste()
        except Exception:
            return ""

    def _safe_clipboard_set(self, value: str) -> None:
        try:
            pyperclip.copy(value or "")
        except Exception:
            pass
