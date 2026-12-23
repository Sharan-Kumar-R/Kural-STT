"""SraVaani engine: device and worker sizing, model loading, and per-call transcription used by the API worker pool."""
import faulthandler
import itertools
import os
import time

from kural_stt import settings

SAMPLE_RATE = 16000
PIECE_SEC = 30
MIN_PIECE_SAMPLES = 1600

_model = None
_device = "cpu"


def pick_device() -> str:
    """The configured device, resolving 'auto' to cuda when a GPU is visible."""
    import torch

    if settings.SRAVAANI_DEVICE != "auto":
        return settings.SRAVAANI_DEVICE
    return "cuda" if torch.cuda.is_available() else "cpu"


def total_ram_gb() -> float:
    """Total system RAM in GB, or 0 when it cannot be read."""
    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1e9
    except (AttributeError, ValueError, OSError):
        try:
            import ctypes

            class Mem(ctypes.Structure):
                _fields_ = [("len", ctypes.c_ulong), ("load", ctypes.c_ulong), ("total", ctypes.c_ulonglong), ("avail", ctypes.c_ulonglong),
                            ("tpf", ctypes.c_ulonglong), ("apf", ctypes.c_ulonglong), ("tv", ctypes.c_ulonglong), ("av", ctypes.c_ulonglong), ("x", ctypes.c_ulonglong)]
            m = Mem()
            m.len = ctypes.sizeof(Mem)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
            return m.total / 1e9
        except Exception:
            return 0.0


def safe_workers(device: str, wanted: int) -> int:
    """Requested worker count, capped so the copies fit in RAM and, on GPU, in GPU memory."""
    import torch

    caps = [wanted]
    ram = total_ram_gb()
    if ram:
        caps.append(int((ram - 4) // settings.SRAVAANI_WORKER_RAM_GB))
    if device.startswith("cuda"):
        caps.append(int(torch.cuda.get_device_properties(0).total_memory / 1e9 // settings.SRAVAANI_WORKER_GPU_GB))
    workers = max(1, min(caps))
    if workers < wanted:
        print(f"capping workers at {workers} (asked {wanted}): {ram:.0f} GB RAM at {settings.SRAVAANI_WORKER_RAM_GB} GB each"
              + (f", GPU at {settings.SRAVAANI_WORKER_GPU_GB} GB each" if device.startswith("cuda") else ""), flush=True)
    return workers


def threads_per_worker(device: str, workers: int) -> int:
    """CPU threads each worker may use: the configured value, else an even split of the cores."""
    if settings.SRAVAANI_THREADS > 0:
        return settings.SRAVAANI_THREADS
    if device.startswith("cuda"):
        return 2
    return max(1, (os.cpu_count() or 1) // workers)


def load_model(device: str = "cpu", threads: int = 0):
    """SraVaani in eval mode on the given device, with TorchScript re-optimisation off when configured (it crashes natively on Windows)."""
    import torch
    from transformers import AutoModel

    if not settings.HF_TOKEN:
        raise SystemExit("Set HF_TOKEN in .env; the SraVaani weights are gated.")
    if threads:
        torch.set_num_threads(threads)
    if not settings.SRAVAANI_JIT_OPT:
        torch._C._jit_set_profiling_executor(False)
        torch._C._jit_set_profiling_mode(False)
        torch._C._set_graph_executor_optimize(False)
    kwargs = {"torch_dtype": torch.float16} if settings.SRAVAANI_FP16 and device.startswith("cuda") else {}
    t0 = time.time()
    model = AutoModel.from_pretrained(settings.SRAVAANI_MODEL, trust_remote_code=True, token=settings.HF_TOKEN, **kwargs)
    model = model.to(device).eval()
    print(f"[pid {os.getpid()}] {model_info(model)['checkpoint']} loaded on {device} with {threads or torch.get_num_threads()} threads "
          f"in {time.time() - t0:.0f}s", flush=True)
    return model


def supports_language(model) -> bool:
    """True when the model can restrict its output to a language's script (SraVaani 1.5 and later)."""
    import inspect

    return "languages" in inspect.signature(model.transcribe).parameters


def model_info(model) -> dict:
    """The loaded checkpoint's name from its model_meta.json (1.0 does not record one) and whether it takes a language."""
    import json
    from pathlib import Path

    name = None
    try:
        source = Path(model.config._name_or_path)
        meta = source / "model_meta.json" if source.is_dir() else None
        if meta is None:
            from huggingface_hub import hf_hub_download

            meta = Path(hf_hub_download(settings.SRAVAANI_MODEL, "model_meta.json", token=settings.HF_TOKEN))
        name = (json.loads(meta.read_text(encoding="utf-8")).get("source_checkpoint") or {}).get("name")
    except Exception:
        pass
    return {"checkpoint": (name or "").removesuffix(".nemo") or "SraVaani-1.0", "language": supports_language(model)}


def decode(audio_path) -> tuple:
    """The call as 16 kHz mono 30-second float32 pieces, plus its length in seconds."""
    import librosa

    audio, _ = librosa.load(audio_path, sr=SAMPLE_RATE, mono=True)
    step = PIECE_SEC * SAMPLE_RATE
    pieces = [audio[i:i + step].copy() for i in range(0, len(audio), step) if len(audio[i:i + step]) > MIN_PIECE_SAMPLES]
    return pieces, round(len(audio) / SAMPLE_RATE, 1)


def run_pieces(model, pieces, batch_size, language=None, blank_penalty=None) -> list:
    """Model text for each piece, sent to the model batch_size pieces at a time, restricted to the language's script when given."""
    import torch

    if language and not supports_language(model):
        raise ValueError(f"language needs SraVaani-1.5 or later; this server runs {settings.SRAVAANI_MODEL}")
    extra = {}
    if language:
        penalty = settings.SRAVAANI_BLANK_PENALTY if blank_penalty is None else blank_penalty
        extra = {"languages": [language], **({"blank_penalty": penalty} if penalty is not None else {})}
    tensors = [torch.from_numpy(p) for p in pieces]
    texts = []
    with torch.inference_mode():
        for s in range(0, len(tensors), batch_size):
            batch = tensors[s:s + batch_size]
            texts += [h.text for h in model.transcribe(batch, batch_size=len(batch), return_hypotheses=True, **extra)]
    return texts


def join_texts(texts) -> str:
    """One transcript from the texts of a call's pieces, in order."""
    return " ".join(t for t in texts if t).strip()


def transcribe_call(model, audio_path, language=None, blank_penalty=None) -> dict:
    """Native-script text of one call plus its audio length, inference time and piece count."""
    pieces, audio_sec = decode(audio_path)
    t0 = time.time()
    texts = run_pieces(model, pieces, settings.SRAVAANI_PIECE_BATCH, language, blank_penalty)
    return {"text": join_texts(texts), "audio_sec": audio_sec, "infer_sec": round(time.time() - t0, 2), "pieces": len(pieces)}


def _collect(requests, first, max_pieces, wait_s) -> list:
    """The first request plus any others that arrive within wait_s, up to about max_pieces pieces."""
    import queue

    group = [first]
    size = len(first[1])
    deadline = time.time() + wait_s
    while size < max_pieces:
        left = deadline - time.time()
        if left <= 0:
            break
        try:
            item = requests.get(timeout=left)
        except queue.Empty:
            break
        if item is None:
            requests.put(None)
            break
        group.append(item)
        size += len(item[1])
    return group


def _run_group(model, group, max_pieces) -> list:
    """Transcribe every call in the group in shared GPU batches, one pass per language; returns one result message per call."""
    options = {item[2] for item in group}
    if len(options) > 1:
        return [msg for opt in options for msg in _run_group(model, [i for i in group if i[2] == opt], max_pieces)]
    language, blank_penalty = next(iter(options))
    flat = [p for _, pieces, _ in group for p in pieces]
    t0 = time.time()
    try:
        texts = run_pieces(model, flat, max_pieces, language, blank_penalty)
    except Exception as ex:
        if len(group) == 1:
            return [(group[0][0], {"error": f"{type(ex).__name__}: {ex}"[:300]})]
        return [msg for item in group for msg in _run_group(model, [item], max_pieces)]
    infer = round(time.time() - t0, 2)
    out, pos = [], 0
    for req_id, pieces, _ in group:
        out.append((req_id, {"text": join_texts(texts[pos:pos + len(pieces)]), "infer_sec": infer, "pieces": len(pieces),
                             "batch_calls": len(group), "batch_pieces": len(flat)}))
        pos += len(pieces)
    return out


def batch_loop(device, threads, requests, results, max_pieces, wait_ms) -> None:
    """GPU process: one model copy that transcribes pieces from many concurrent calls together."""
    settings.LOG_DIR.mkdir(parents=True, exist_ok=True)
    faulthandler.enable(file=open(settings.FAULT_LOG, "a"), all_threads=True)
    model = load_model(device, threads)
    results.put(("ready", {"device": device, **model_info(model)}))
    for group_id in itertools.count():
        first = requests.get()
        if first is None:
            return
        for req_id, payload in _run_group(model, _collect(requests, first, max_pieces, wait_ms / 1000), max_pieces):
            results.put((req_id, {**payload, "group": group_id}))


def _init_worker(device: str, threads: int) -> None:
    """Load one model copy per worker process."""
    global _model, _device
    settings.LOG_DIR.mkdir(parents=True, exist_ok=True)
    faulthandler.enable(file=open(settings.FAULT_LOG, "a"), all_threads=True)
    _device = device
    _model = load_model(device, threads)


def _ready() -> dict:
    """Confirm a worker has its model loaded; returns its device, checkpoint and language support."""
    return {"device": _device, **model_info(_model)}


def _work_file(path: str, language=None, blank_penalty=None) -> dict:
    """Transcribe one audio file at an absolute path inside a worker."""
    return {**transcribe_call(_model, path, language, blank_penalty), "device": _device}
