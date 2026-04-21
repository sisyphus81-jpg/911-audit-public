from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from .codex_bridge import CodexWindowBridge
from .service import MobileConsoleService


ROOT_DIR = Path(__file__).resolve().parents[2]
STATIC_DIR = Path(__file__).resolve().parent / "static"


class ChatRequest(BaseModel):
    message: str
    session_id: str | None = None
    access_key: str | None = None
    openai_api_key: str | None = None
    submit: bool | None = True


def create_app() -> FastAPI:
    service = MobileConsoleService(ROOT_DIR)
    bridge = CodexWindowBridge(ROOT_DIR)
    app = FastAPI(title="大乐透手机工作台")
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/")
    def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/api/status")
    def status() -> JSONResponse:
        payload = service.status()
        try:
            payload["bridge"] = bridge.status()
        except Exception as exc:
            payload["bridge"] = {"connected": False, "error": str(exc)}
        return JSONResponse(payload)

    @app.get("/api/bridge/snapshot")
    def bridge_snapshot() -> Response:
        try:
            return Response(content=bridge.snapshot_png(), media_type="image/png")
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    @app.post("/api/bridge/send")
    def bridge_send(payload: ChatRequest) -> JSONResponse:
        try:
            service.check_access_key(payload.access_key)
            return JSONResponse(bridge.send_message(payload.message, submit=bool(payload.submit)))
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    @app.post("/api/bridge/clear")
    def bridge_clear(payload: ChatRequest) -> JSONResponse:
        try:
            service.check_access_key(payload.access_key)
            return JSONResponse(bridge.clear_input())
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    @app.post("/api/bridge/read")
    def bridge_read(payload: ChatRequest) -> JSONResponse:
        try:
            service.check_access_key(payload.access_key)
            return JSONResponse(bridge.read_visible_text())
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    @app.post("/api/chat")
    def chat(payload: ChatRequest) -> JSONResponse:
        try:
            service.check_access_key(payload.access_key)
            return JSONResponse(service.chat(payload.message, payload.session_id, payload.openai_api_key))
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    return app
