"""FastAPI app: POST /match, GET /songs, GET /health, GET / (recording page).

Run:  uvicorn humtosong.service.app:app --host 0.0.0.0 --port 8000 --no-access-log
Config: environment variables, see settings.py. Matching config: frozen-v1.
"""
from __future__ import annotations

import logging
import re
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, Response

from . import feedback, jsonlog, refset
from .engine import FROZEN, TAG, Engine, ServiceError
from .jsonlog import log
from .settings import Settings

STATIC = Path(__file__).parent / "static"
_RID_OK = re.compile(r"^[A-Za-z0-9_.-]{1,64}$")


def create_app(settings: Settings | None = None) -> FastAPI:
    s = settings or Settings.from_env()
    jsonlog.configure(s.log_level)
    engine = Engine(s)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        t0 = time.perf_counter()
        info = engine.load()
        log("startup", config_tag=TAG, crepe_model=s.crepe_model, git_sha=s.git_sha,
            matching={k: list(v) if isinstance(v, tuple) else v for k, v in FROZEN.items()},
            top_k=s.top_k, max_audio_sec=s.max_audio_sec, threads=s.threads or "default",
            startup_ms=round((time.perf_counter() - t0) * 1000), **info)
        yield
        log("shutdown")

    app = FastAPI(title="Hum-to-Song", version=TAG, lifespan=lifespan)

    def err(rid: str, status: int, code: str, message: str) -> JSONResponse:
        return JSONResponse({"error": {"code": code, "message": message}, "request_id": rid}, status_code=status)

    @app.middleware("http")
    async def request_context(request: Request, call_next):
        rid = request.headers.get("x-request-id", "")
        rid = rid if _RID_OK.match(rid) else uuid.uuid4().hex[:16]
        request.state.request_id = rid
        t0 = time.perf_counter()
        try:
            response = await call_next(request)
        except Exception as e:  # last resort; endpoints handle their own errors
            log("unhandled_error", logging.ERROR, exc_info=(type(e), e, e.__traceback__), request_id=rid,
                method=request.method, path=request.url.path)
            response = err(rid, 500, "internal_error", "internal error")
        response.headers["X-Request-ID"] = rid
        if request.url.path != "/health":  # keep health-check noise out of the logs
            share = getattr(request.state, "voiced_share", None)   # set by /match
            log("request", request_id=rid, method=request.method, path=request.url.path,
                status=response.status_code, duration_ms=round((time.perf_counter() - t0) * 1000, 1),
                **({} if share is None else {"voiced_share": share}))
        return response

    @app.exception_handler(RequestValidationError)
    async def validation_error(request: Request, exc: RequestValidationError):
        rid = getattr(request.state, "request_id", "-")
        log("bad_request", logging.WARNING, request_id=rid, path=request.url.path, detail=str(exc.errors())[:300])
        return err(rid, 422, "bad_request", "expected multipart form field 'audio' with the recording")

    @app.get("/health")
    def health():
        body = {"status": "ok" if engine.ready else "starting", "ready": engine.ready,
                "version": s.git_sha, "config_tag": TAG, "crepe_model": s.crepe_model}
        if engine.ready:
            body.update(references=len(engine.ref.songs), classes=engine.n_classes)
        return JSONResponse(body, status_code=200 if engine.ready else 503)

    @app.get("/songs")
    def songs():
        """Songs the demo can recognise: {id, artist, title} only. No audio, MIDI, contours or paths."""
        if not engine.ready:
            return JSONResponse({"error": {"code": "starting", "message": "service is starting"}}, status_code=503)
        rows = refset.song_list(engine.ref)
        if not rows:
            return {"titles_available": False, "count": 0, "songs": [],
                    "message": "no titles available: this reference set has no artist/title information"}
        return {"titles_available": True, "count": len(rows), "songs": rows}

    @app.post("/match")
    def match(request: Request, audio: UploadFile = File(...)):
        rid = request.state.request_id
        t_all = time.perf_counter()
        try:
            limit = s.max_upload_mb * 1024 * 1024
            data = audio.file.read(limit + 1)
            if len(data) > limit:
                raise ServiceError(413, "upload_too_large", f"upload is larger than {s.max_upload_mb} MB")
            if not data:
                raise ServiceError(422, "empty_upload", "the uploaded file is empty")
            t0 = time.perf_counter()
            wav = engine.decode(data)
            decode_ms = (time.perf_counter() - t0) * 1000
            results, tm, info = engine.match(wav)
            tm.decode_ms = decode_ms
            share = request.state.voiced_share = info["voiced_share"]
            total_ms = (time.perf_counter() - t_all) * 1000
            audio_sec = len(wav) / 16000
            warnings = []
            if info["query_sec"] < s.warn_below_sec:
                warnings.append(f"only {info['query_sec']:.1f} s of voiced humming detected: hums under "
                                f"{s.warn_below_sec:g} s are much less reliable, hum 8-10 s")
            timings = {"decode": round(tm.decode_ms, 1), "pitch": round(tm.pitch_ms, 1),
                       "match": round(tm.match_ms, 1), "queue": round(tm.queue_ms, 1),
                       "total": round(total_ms, 1)}
            conf = info["confidence"]
            log("match", request_id=rid, upload_bytes=len(data), audio_sec=round(audio_sec, 2),
                query_sec=info["query_sec"], voiced_share=share, quality=info["quality"],
                margin=conf["margin"], sure=conf["sure"], top1=results[0]["song"], top1_cost=results[0]["cost"],
                timings_ms=timings)
            return {"request_id": rid, "results": results, "audio_sec": round(audio_sec, 2),
                    "query_sec": info["query_sec"], "timings_ms": timings, "warnings": warnings,
                    "voiced_share": share, "tip": feedback.voicing_tip(share),
                    "quality": info["quality"], "confidence": conf, "alignment": info["alignment"],
                    "config": {"tag": TAG, "crepe_model": s.crepe_model}}
        except ServiceError as e:
            request.state.voiced_share = e.voiced_share
            log("match_rejected", logging.WARNING, request_id=rid, code=e.code, error=e.message,
                duration_ms=round((time.perf_counter() - t_all) * 1000, 1))
            return err(rid, e.status, e.code, e.message)
        except Exception as e:
            log("match_failed", logging.ERROR, exc_info=(type(e), e, e.__traceback__), request_id=rid,
                duration_ms=round((time.perf_counter() - t_all) * 1000, 1))
            return err(rid, 500, "internal_error", "internal error")

    @app.get("/", include_in_schema=False)
    def index():
        return FileResponse(STATIC / "index.html", media_type="text/html")

    @app.get("/favicon.ico", include_in_schema=False)
    def favicon():
        return Response(status_code=204)

    return app


app = create_app()
