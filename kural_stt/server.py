"""HTTP transcription service: POST audio, get SraVaani native-script text back, from one batched GPU model or a pool of model workers."""
import asyncio
import ipaddress
import itertools
import multiprocessing
import os
import queue
import socket
import secrets
import tempfile
import threading
import time
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from contextlib import asynccontextmanager
from typing import Optional
from urllib.parse import urljoin, urlparse

import requests
from fastapi import FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.responses import JSONResponse

from kural_stt import settings
from kural_stt import transcribe as tr

AUDIO_EXTENSIONS = {".mp3", ".wav", ".m4a", ".ogg", ".flac", ".aac", ".amr", ".webm"}
CHUNK = 1 << 20
MIN_KEY_LENGTH = 24
MAX_REDIRECTS = 5

state = {"pool": None, "batcher": None, "mode": None, "device": None, "workers": 0, "threads": 0, "started": None,
         "inflight": 0, "served": 0, "failed": 0, "model_info": None}
pool_lock = asyncio.Lock()


class Batcher:
    """One GPU process holding one model; pieces from concurrent calls are transcribed together in shared batches."""

    def __init__(self, device: str, threads: int):
        self.device, self.threads = device, threads
        self.ctx = multiprocessing.get_context("spawn")
        self.futures = {}
        self.ids = itertools.count()
        self.lock = threading.Lock()
        self.gen = 0
        self.loop = None
        self.proc = None
        self.batches = 0
        self.batch_pieces = 0
        self.restarts = 0

    def start(self) -> None:
        """Start a GPU process, route new calls to it at once, and block until its model is loaded."""
        requests, results = self.ctx.Queue(), self.ctx.Queue()
        proc = self.ctx.Process(target=tr.batch_loop, daemon=True, args=(self.device, self.threads, requests, results,
                                                                         settings.SRAVAANI_BATCH_PIECES, settings.SRAVAANI_BATCH_WAIT_MS))
        proc.start()
        with self.lock:
            self.requests, self.results, self.proc = requests, results, proc
            self.gen += 1
        while True:
            try:
                msg = results.get(timeout=5)
            except queue.Empty:
                if not proc.is_alive():
                    raise RuntimeError("The GPU process exited while loading the model; see the log above.")
                continue
            if msg[0] == "ready":
                state["model_info"] = msg[1]
                return

    def run_reader(self, loop) -> None:
        """Start the thread that hands results back to waiting requests."""
        self.loop = loop
        threading.Thread(target=self._read, daemon=True).start()

    def _resolve(self, req_id, payload) -> None:
        """Complete one waiting request with its result, if it is still waiting."""
        with self.lock:
            fut, _ = self.futures.pop(req_id, (None, None))
        if fut is not None:
            self.loop.call_soon_threadsafe(lambda: fut.done() or fut.set_result(payload))

    def _restart(self) -> None:
        """Replace a dead GPU process and fail every call that was queued on it so it can be retried."""
        print("GPU process crashed natively; restarting it", flush=True)
        old = self.gen
        self.restarts += 1
        self.start()
        with self.lock:
            lost = [req_id for req_id, (_, gen) in self.futures.items() if gen <= old]
        for req_id in lost:
            self._resolve(req_id, {"error": "crashed"})

    def _read(self) -> None:
        """Forward GPU results to requests; restart the GPU process if it dies."""
        last_group = None
        while True:
            try:
                req_id, payload = self.results.get(timeout=5)
            except queue.Empty:
                if not self.proc.is_alive():
                    self._restart()
                continue
            if "batch_pieces" in payload and payload.get("group") != last_group:
                self.batches += 1
                self.batch_pieces += payload["batch_pieces"]
                last_group = payload["group"]
            self._resolve(req_id, payload)

    async def transcribe(self, pieces, language=None, blank_penalty=None) -> dict:
        """Queue one call's pieces for the GPU and wait for its text."""
        fut = asyncio.get_running_loop().create_future()
        req_id = next(self.ids)
        with self.lock:
            self.futures[req_id] = (fut, self.gen)
            self.requests.put((req_id, pieces, (language, blank_penalty)))
        return await fut

    def stop(self) -> None:
        """Ask the GPU process to exit."""
        if self.proc and self.proc.is_alive():
            self.requests.put(None)


def new_pool() -> ProcessPoolExecutor:
    """A fresh worker pool, each process holding one model copy."""
    ctx = multiprocessing.get_context("spawn")
    return ProcessPoolExecutor(max_workers=state["workers"], mp_context=ctx, initializer=tr._init_worker,
                               initargs=(state["device"], state["threads"]))


async def warm_up(pool: ProcessPoolExecutor) -> None:
    """Start every worker and load its model before the first request arrives."""
    loop = asyncio.get_running_loop()
    ready = await asyncio.gather(*[loop.run_in_executor(pool, tr._ready) for _ in range(state["workers"])])
    state["model_info"] = ready[0]


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Create and warm the worker pool on startup, shut it down on exit."""
    if not settings.HF_TOKEN:
        raise SystemExit("Set HF_TOKEN in .env and accept the model's terms on Hugging Face; the SraVaani weights are gated.")
    key = settings.SRAVAANI_API_KEY
    if not key and not settings.SRAVAANI_ALLOW_NO_KEY:
        raise SystemExit("Set SRAVAANI_API_KEY in .env (24+ random characters) before starting the API. "
                         "Only on a fully private network, set SRAVAANI_ALLOW_NO_KEY=1 instead.")
    if key and (len(key) < MIN_KEY_LENGTH or key.startswith("change_me")):
        raise SystemExit(f"SRAVAANI_API_KEY is too weak: use at least {MIN_KEY_LENGTH} random characters, "
                         "e.g. python -c \"import secrets; print(secrets.token_urlsafe(32))\"")
    state["device"] = tr.pick_device()
    mode = settings.SRAVAANI_MODE
    state["mode"] = mode if mode in ("batch", "pool") else ("batch" if state["device"].startswith("cuda") else "pool")
    if state["mode"] == "batch":
        state["workers"] = 1
        state["threads"] = tr.threads_per_worker(state["device"], 1)
        state["batcher"] = Batcher(state["device"], state["threads"])
        print(f"loading one batched SraVaani model on {state['device']} (up to {settings.SRAVAANI_BATCH_PIECES} pieces per batch, "
              f"{settings.SRAVAANI_BATCH_WAIT_MS} ms wait)...", flush=True)
        await asyncio.to_thread(state["batcher"].start)
        state["batcher"].run_reader(asyncio.get_running_loop())
    else:
        state["workers"] = tr.safe_workers(state["device"], max(1, settings.SRAVAANI_WORKERS))
        state["threads"] = tr.threads_per_worker(state["device"], state["workers"])
        state["pool"] = new_pool()
        print(f"loading {state['workers']} SraVaani workers on {state['device']} ({state['threads']} threads each)...", flush=True)
        await warm_up(state["pool"])
    state["started"] = time.time()
    print(f"ready: {state['model_info']['checkpoint']}", flush=True)
    yield
    if state["batcher"]:
        state["batcher"].stop()
    if state["pool"]:
        state["pool"].shutdown(wait=False, cancel_futures=True)


app = FastAPI(title="Kural-STT", version="1.0", lifespan=lifespan,
              description="SraVaani speech-to-text for Indian-language calls (1.0 or 1.5, set by SRAVAANI_MODEL). "
                          "Returns native-script text; no translation.")


def check_key(authorization: Optional[str], x_api_key: Optional[str]) -> None:
    """Reject the request unless it carries SRAVAANI_API_KEY, when one is configured."""
    expected = settings.SRAVAANI_API_KEY
    if not expected:
        return
    given = x_api_key or (authorization[7:] if authorization and authorization.lower().startswith("bearer ") else None)
    if not given or not secrets.compare_digest(given, expected):
        raise HTTPException(status_code=401, detail="Missing or wrong API key. Send it as 'X-API-Key: <key>' or 'Authorization: Bearer <key>'.")


class GuardUploads:
    """Reject /transcribe requests with a wrong key, no Content-Length or an oversized body before any of the body is read."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] == "http" and scope["method"] == "POST" and scope["path"].rstrip("/") == "/transcribe":
            headers = {k.decode("latin-1").lower(): v.decode("latin-1") for k, v in scope["headers"]}
            error = None
            try:
                check_key(headers.get("authorization"), headers.get("x-api-key"))
            except HTTPException as ex:
                error = (ex.status_code, ex.detail)
            if not error:
                length = headers.get("content-length")
                if length is None:
                    error = (411, "Send a Content-Length header; chunked uploads are not accepted.")
                elif not length.isdigit() or int(length) > (settings.SRAVAANI_MAX_UPLOAD_MB + 1) * CHUNK:
                    error = (413, f"Request larger than {settings.SRAVAANI_MAX_UPLOAD_MB} MB.")
            if error:
                state["failed"] += 1
                await JSONResponse({"detail": error[1]}, status_code=error[0])(scope, receive, send)
                return
        await self.app(scope, receive, send)


app.add_middleware(GuardUploads)


async def save_upload(upload: UploadFile, path: str) -> int:
    """Stream an uploaded file to disk, enforcing the size limit; returns bytes written."""
    limit = settings.SRAVAANI_MAX_UPLOAD_MB * CHUNK
    size = 0
    with open(path, "wb") as out:
        while chunk := await upload.read(CHUNK):
            size += len(chunk)
            if size > limit:
                raise HTTPException(status_code=413, detail=f"File larger than {settings.SRAVAANI_MAX_UPLOAD_MB} MB.")
            out.write(chunk)
    return size


def check_public_url(url: str) -> None:
    """Reject URLs that are not http(s) or that resolve to a private, loopback or otherwise internal address."""
    parts = urlparse(url)
    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise HTTPException(status_code=400, detail="url must be an http:// or https:// address.")
    if settings.SRAVAANI_ALLOW_PRIVATE_URLS:
        return
    try:
        infos = socket.getaddrinfo(parts.hostname, parts.port or (443 if parts.scheme == "https" else 80))
    except socket.gaierror:
        raise HTTPException(status_code=502, detail="Could not resolve the url's host name.")
    for info in infos:
        ip = ipaddress.ip_address(info[4][0])
        if not ip.is_global:
            raise HTTPException(status_code=400, detail="url points to a private or internal address, which is not allowed.")


def fetch_url(url: str, referer: Optional[str], path: str) -> int:
    """Download a public recording URL to disk, checking every redirect and enforcing the size limit; returns bytes written."""
    limit = settings.SRAVAANI_MAX_UPLOAD_MB * CHUNK
    size = 0
    try:
        for _ in range(MAX_REDIRECTS + 1):
            check_public_url(url)
            r = requests.get(url, headers={"Referer": referer} if referer else {}, stream=True, timeout=120, allow_redirects=False)
            if r.is_redirect and r.headers.get("location"):
                url = urljoin(url, r.headers["location"])
                r.close()
                continue
            break
        else:
            raise HTTPException(status_code=502, detail="Too many redirects.")
        with r:
            if r.status_code != 200:
                raise HTTPException(status_code=502, detail=f"Could not download the url: HTTP {r.status_code}")
            with open(path, "wb") as out:
                for chunk in r.iter_content(CHUNK):
                    size += len(chunk)
                    if size > limit:
                        raise HTTPException(status_code=413, detail=f"Recording larger than {settings.SRAVAANI_MAX_UPLOAD_MB} MB.")
                    out.write(chunk)
    except requests.RequestException as ex:
        raise HTTPException(status_code=502, detail=f"Could not download the url: {type(ex).__name__}")
    if size < 1000:
        raise HTTPException(status_code=502, detail=f"Downloaded file is too small to be audio ({size} bytes).")
    return size


async def run_in_pool(path: str, language: Optional[str] = None, blank_penalty: Optional[float] = None) -> dict:
    """Transcribe one file in the worker pool, rebuilding the pool once if a worker crashed natively."""
    loop = asyncio.get_running_loop()
    for attempt in range(2):
        pool = state["pool"]
        try:
            return await asyncio.wait_for(loop.run_in_executor(pool, tr._work_file, path, language, blank_penalty), timeout=settings.SRAVAANI_REQUEST_TIMEOUT)
        except BrokenProcessPool:
            async with pool_lock:
                if state["pool"] is pool:
                    print("worker crashed natively; restarting the pool", flush=True)
                    state["pool"] = new_pool()
                    await warm_up(state["pool"])
            if attempt:
                raise HTTPException(status_code=500, detail="The model crashed on this audio twice.")
        except asyncio.TimeoutError:
            raise HTTPException(status_code=504, detail=f"Transcription took longer than {settings.SRAVAANI_REQUEST_TIMEOUT} s.")


async def run_batched(path: str, language: Optional[str] = None, blank_penalty: Optional[float] = None) -> dict:
    """Decode one file here, then transcribe its pieces in the shared GPU batches, retrying once if the GPU process crashed."""
    pieces, audio_sec = await asyncio.to_thread(tr.decode, path)
    for attempt in range(2):
        try:
            out = await asyncio.wait_for(state["batcher"].transcribe(pieces, language, blank_penalty), timeout=settings.SRAVAANI_REQUEST_TIMEOUT)
        except asyncio.TimeoutError:
            raise HTTPException(status_code=504, detail=f"Transcription took longer than {settings.SRAVAANI_REQUEST_TIMEOUT} s.")
        if out.get("error") == "crashed":
            if attempt:
                raise HTTPException(status_code=500, detail="The model crashed on this audio twice.")
            continue
        if out.get("error"):
            raise HTTPException(status_code=422, detail=f"Could not transcribe this audio: {out['error']}"[:300])
        return {"text": out["text"], "audio_sec": audio_sec, "infer_sec": out["infer_sec"], "pieces": out["pieces"],
                "batch_calls": out["batch_calls"], "batch_pieces": out["batch_pieces"], "device": state["device"]}


@app.get("/health")
def health() -> dict:
    """Service status: device, worker count and request counters."""
    b = state["batcher"]
    batching = {"batches": b.batches, "avg_batch_pieces": round(b.batch_pieces / b.batches, 1) if b.batches else 0,
                "gpu_restarts": b.restarts} if b else {}
    info = state.get("model_info") or {}
    return {"status": "ok" if state["started"] else "starting", "model": settings.SRAVAANI_MODEL,
            "checkpoint": info.get("checkpoint"), "language_option": info.get("language", False), "device": state["device"],
            "mode": state["mode"], **batching,
            "workers": state["workers"], "threads_per_worker": state["threads"], "busy": state["inflight"],
            "served": state["served"], "failed": state["failed"],
            "uptime_sec": round(time.time() - state["started"]) if state["started"] else 0,
            "auth_required": bool(settings.SRAVAANI_API_KEY)}


@app.post("/transcribe")
async def transcribe(file: Optional[UploadFile] = File(None, description="Audio file: mp3, wav, m4a, ogg, flac..."),
                     url: Optional[str] = Form(None, description="Or a recording URL to download instead of uploading"),
                     referer: Optional[str] = Form(None, description="Referer header for the url download, e.g. https://example.com/"),
                     call_id: Optional[str] = Form(None, description="Optional id echoed back in the response"),
                     language: Optional[str] = Form(None, description="SraVaani 1.5+: keep the output in this language's script "
                                                    "(English words stay in Latin), e.g. tamil or ta. Default: detected"),
                     blank_penalty: Optional[float] = Form(None, ge=0, le=10, description="SraVaani 1.5+, with language: raise when "
                                                           "output is too short, lower if it repeats. Default: SRAVAANI_BLANK_PENALTY"),
                     authorization: Optional[str] = Header(None), x_api_key: Optional[str] = Header(None)) -> dict:
    """Transcribe one recording with SraVaani and return its native-script text."""
    check_key(authorization, x_api_key)
    if bool(file) == bool(url):
        raise HTTPException(status_code=400, detail="Send exactly one of: a 'file' upload or a 'url' form field.")
    language = (language or "").strip() or None
    if blank_penalty is not None and not language:
        raise HTTPException(status_code=400, detail="'blank_penalty' only applies together with 'language'.")
    if language and not (state.get("model_info") or {}).get("language"):
        raise HTTPException(status_code=400, detail=f"'language' needs SraVaani-1.5 or later; this server runs {settings.SRAVAANI_MODEL}.")
    if url and not settings.SRAVAANI_ALLOW_URL:
        raise HTTPException(status_code=400, detail="URL downloads are switched off on this server; upload the file instead.")
    if state["inflight"] >= state["workers"] + settings.SRAVAANI_MAX_QUEUE:
        raise HTTPException(status_code=503, detail="Server busy: too many recordings queued. Retry shortly.", headers={"Retry-After": "30"})
    suffix = os.path.splitext(file.filename or "")[1].lower() if file else os.path.splitext(url.split("?")[0])[1].lower()
    suffix = suffix if suffix in AUDIO_EXTENSIONS else ".audio"
    fd, path = tempfile.mkstemp(suffix=suffix, prefix="kural_")
    os.close(fd)
    t0 = time.time()
    state["inflight"] += 1
    try:
        size = await save_upload(file, path) if file else await asyncio.to_thread(fetch_url, url, referer, path)
        try:
            result = await (run_batched(path, language, blank_penalty) if state["batcher"] else run_in_pool(path, language, blank_penalty))
        except HTTPException:
            raise
        except Exception as ex:
            if type(ex).__name__ in ("NoBackendError", "LibsndfileError", "DecodeError"):
                raise HTTPException(status_code=415, detail="Not a readable audio file. Send mp3, wav, m4a, ogg or flac.")
            raise HTTPException(status_code=422, detail=f"Could not transcribe this audio: {type(ex).__name__}: {ex}"[:300])
        state["served"] += 1
        return {"call_id": call_id, **result, "language": language, "bytes": size, "total_sec": round(time.time() - t0, 2),
                "x_real_time": round(result["audio_sec"] / max(result["infer_sec"], 0.01), 1)}
    except HTTPException:
        state["failed"] += 1
        raise
    finally:
        state["inflight"] -= 1
        try:
            os.remove(path)
        except OSError:
            pass


def main() -> None:
    """Run the service with uvicorn on SRAVAANI_HOST:SRAVAANI_PORT (one web process; the model workers live in its pool)."""
    import uvicorn

    uvicorn.run(app, host=settings.SRAVAANI_HOST, port=settings.SRAVAANI_PORT, workers=1)


if __name__ == "__main__":
    main()
