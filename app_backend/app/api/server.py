"""FastAPI app: POST /api/chat (SSE or JSON) and the prebuilt React UI at /.

Run with:  uvicorn app.api.server:app --port 8000
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app.api.transport import to_json, to_sse
from app.bootstrap import Services, build_services
from app.core.config import load_settings

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")


class UIStaticFiles(StaticFiles):
    """Serves app_ui/dist. index.html is never cached, so a rebuilt UI (new hashed
    asset names) shows up on reload; the hashed assets themselves can be cached."""

    async def get_response(self, path: str, scope):
        response = await super().get_response(path, scope)
        if getattr(response, "media_type", None) == "text/html":
            response.headers["Cache-Control"] = "no-cache"
        return response


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4000)
    # No id means a new conversation, so each such question starts clean.
    conversation_id: str | None = Field(default=None, pattern=r"^[A-Za-z0-9_-]{1,64}$")
    # Explicit switch; otherwise `Accept: text/event-stream` selects SSE.
    stream: bool | None = None


def create_app(services: Services | None = None) -> FastAPI:
    settings = services.settings if services else load_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.services = services or build_services(settings)
        yield

    app = FastAPI(title="10-K Research Assistant", lifespan=lifespan)

    @app.get("/api/health")
    async def health(request: Request) -> dict:
        s: Services = request.app.state.services
        return {"ok": True, "model": s.settings.agent_model, "api_key_set": bool(s.settings.fireworks_api_key)}

    @app.post("/api/chat")
    async def chat(body: ChatRequest, request: Request):
        s: Services = request.app.state.services
        events = s.runner.run(body.question, body.conversation_id)
        wants_stream = (
            body.stream
            if body.stream is not None
            else "text/event-stream" in request.headers.get("accept", "")
        )
        if wants_stream:
            return StreamingResponse(
                to_sse(events),
                media_type="text/event-stream",
                headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
            )
        status, payload = await to_json(events)
        return JSONResponse(payload, status_code=status)

    # Mounted last so /api routes take precedence.
    dist_dir = settings.ui_dist
    if dist_dir.is_dir():
        app.mount("/", UIStaticFiles(directory=dist_dir, html=True), name="ui")
    else:
        logging.getLogger(__name__).warning("UI not built: %s missing (run `npm run build` in app_ui/)", dist_dir)

    return app


app = create_app()
