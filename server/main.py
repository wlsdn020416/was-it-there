"""Run with uv run uvicorn server.main:app --workers 1."""
import asyncio
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
import logging

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from starlette.datastructures import UploadFile
from starlette.formparsers import MultiPartException, MultiPartParser

from .analysis import Engine, InvalidPhoto, reason

MAX_FILE = 20 * 1024 * 1024
MAX_BODY = 2 * MAX_FILE + 64 * 1024
SIDES = ("front", "rear", "left", "right")


class MemoryParser(MultiPartParser):
    # The stream is capped below this threshold, so uploads never roll to disk.
    spool_max_size = MAX_BODY + 1


async def bounded_stream(request):
    size = 0
    async for chunk in request.stream():
        size += len(chunk)
        if size > MAX_BODY:
            raise MultiPartException("Request too large")
        yield chunk


async def read_photos(request, fields):
    if request.headers.get("content-type", "").split(";")[0].lower() != "multipart/form-data":
        raise InvalidPhoto()
    parser = MemoryParser(request.headers, bounded_stream(request), max_files=len(fields), max_fields=1)
    form = await parser.parse()
    try:
        side = form.get("side")
        files = [form.get(name) for name in fields]
        if side not in SIDES or any(not isinstance(f, UploadFile) or
                                    not f.size or f.size > MAX_FILE for f in files):
            raise InvalidPhoto()
        return [side, *[await photo.read() for photo in files]]
    finally:
        await form.close()


@asynccontextmanager
async def lifespan(app):
    with ThreadPoolExecutor(max_workers=1) as worker:
        app.state.worker = worker
        app.state.lock = asyncio.Lock()
        app.state.engine = await asyncio.get_running_loop().run_in_executor(worker, Engine)
        yield


app = FastAPI(lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["GET", "POST"],
                   allow_headers=["*"])


@app.get("/api/v1/health")
async def health():
    device = app.state.engine.device
    peak = None
    if device == "cuda":
        import torch

        peak = round(torch.cuda.max_memory_allocated() / (1024 ** 2))
    return dict(ok=True, version="1", device=device, models_loaded=True, gpu_memory_mb=peak)


def error(status, code):
    return JSONResponse(dict(version="1", status="error", hold_reasons=[reason(code)]),
                        status_code=status)


async def analyze(request, operation, fields):
    async with app.state.lock:
        try:
            args = await read_photos(request, fields)
            return await asyncio.get_running_loop().run_in_executor(app.state.worker, operation, *args)
        except (InvalidPhoto, MultiPartException):
            return error(400, "image_unreadable")
        except Exception:
            logging.exception("Photo analysis failed")
            return error(503, "server_busy")


@app.post("/api/v1/check")
async def check(request: Request):
    return await analyze(request, app.state.engine.check, ("photo",))


@app.post("/api/v1/compare")
async def compare(request: Request):
    return await analyze(request, app.state.engine.compare, ("before", "after"))
