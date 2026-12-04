"""The single-user FastAPI studio and persistent run lifecycle."""
import asyncio
import json
import os
import re
import secrets
import sqlite3
import time
from contextlib import asynccontextmanager, closing
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse, Response
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from .detectors import Detectors
from .document import MAX_BYTES, validate_source
from .models import BASEBALL, BaseballDemo, ResponsesProvider
from .search import Search

ROOT = Path(__file__).parent
RETENTION = 24 * 60 * 60
COOKIE = "darwinwrite_session"
templates = Jinja2Templates(directory=ROOT / "templates")


class Store:
    def __init__(self, path):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        with closing(self.connect()) as db, db:
            db.execute("PRAGMA journal_mode=WAL")
            db.execute("""
                CREATE TABLE IF NOT EXISTS runs (
                    id TEXT PRIMARY KEY, owner TEXT NOT NULL, created REAL NOT NULL,
                    state TEXT NOT NULL, format TEXT NOT NULL, progress TEXT NOT NULL, result TEXT
                )
            """)
            db.execute("UPDATE runs SET state = 'interrupted' WHERE state IN ('queued', 'running')")
            db.execute("CREATE INDEX IF NOT EXISTS run_expiry ON runs(created)")
        path.chmod(0o600)
        self.expire()

    def connect(self):
        db = sqlite3.connect(self.path, timeout=5)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA secure_delete=ON")
        return db

    def expire(self):
        with closing(self.connect()) as db, db:
            db.execute("DELETE FROM runs WHERE created < ? AND state NOT IN ('queued', 'running')",
                       (time.time() - RETENTION,))
        with closing(self.connect()) as db:
            db.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchall()

    def insert(self, owner, format):
        run_id = secrets.token_urlsafe(18)
        with closing(self.connect()) as db, db:
            db.execute("INSERT INTO runs VALUES (?, ?, ?, 'queued', ?, '{}', NULL)",
                       (run_id, owner, time.time(), format))
        return run_id

    def update(self, run_id, state, progress=None, result=None):
        with closing(self.connect()) as db, db:
            db.execute("""UPDATE runs SET state = ?, progress = COALESCE(?, progress),
                       result = COALESCE(?, result) WHERE id = ?""",
                       (state, json.dumps(progress) if progress is not None else None,
                        json.dumps(result) if result is not None else None, run_id))

    def get(self, run_id, owner):
        with closing(self.connect()) as db:
            row = db.execute("SELECT * FROM runs WHERE id = ? AND owner = ?", (run_id, owner)).fetchone()
        if row is None or row["created"] < time.time() - RETENTION:
            raise HTTPException(404, "Run not found.")
        result = dict(row)
        result.pop("owner")
        result["progress"] = json.loads(result["progress"])
        result["result"] = json.loads(result["result"]) if result["result"] else None
        return result

    def delete(self, run_id, owner):
        with closing(self.connect()) as db, db:
            db.execute("DELETE FROM runs WHERE id = ? AND owner = ?", (run_id, owner))
        with closing(self.connect()) as db:
            db.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchall()


@asynccontextmanager
async def lifespan(app):
    app.state.store = Store(Path(os.environ.get("DARWINWRITE_DATA", "data")) / "runs.sqlite3")
    app.state.detectors = Detectors()
    app.state.jobs = {}
    app.state.capacity = asyncio.Semaphore(1)

    async def cleanup():
        while True:
            await asyncio.sleep(300)
            app.state.store.expire()

    cleanup_task = asyncio.create_task(cleanup())
    yield
    cleanup_task.cancel()
    tasks = [task for task, _ in app.state.jobs.values()]
    for task in tasks:
        task.cancel()
    await asyncio.gather(cleanup_task, *tasks, return_exceptions=True)


app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
app.mount("/static", StaticFiles(directory=ROOT / "static"), name="static")


def session(request):
    owner = request.cookies.get(COOKIE, "")
    if owner and re.fullmatch(r"[A-Za-z0-9_-]{32}", owner):
        return owner
    return secrets.token_urlsafe(24)


def page(request, context=None, status=200):
    response = templates.TemplateResponse(request=request, name="studio.html", context={
        "run": None, "error": "", "source": "", "format": "text", "requirements": "",
        "sample": "", "hosted": bool(os.environ.get("OPENAI_API_KEY")), **(context or {}),
    }, status_code=status)
    return response


@app.middleware("http")
async def protect(request: Request, call_next):
    length = request.headers.get("content-length")
    if length and (not length.isdecimal() or int(length) > MAX_BYTES * 3):
        return Response("Request is too large.", status_code=413)
    request.state.owner = session(request)
    if request.method == "POST":
        origin = request.headers.get("origin")
        fetch_site = request.headers.get("sec-fetch-site")
        remote_origin = origin and origin.split("://")[-1].rstrip("/") != request.headers.get("host")
        if fetch_site in {"cross-site", "same-site"} or (fetch_site != "same-origin" and remote_origin):
            return Response("Cross-origin form submission blocked.", status_code=403)
    response = await call_next(request)
    if not request.url.path.startswith("/static/"):
        response.headers["Cache-Control"] = "no-store"
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["X-Frame-Options"] = "DENY"
        if request.cookies.get(COOKIE) != request.state.owner:
            response.set_cookie(COOKIE, request.state.owner, httponly=True, samesite="strict",
                                secure=request.url.scheme == "https")
    return response


@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    return page(request)


async def execute(app, run_id, text, sample, requirements, demo, cancelled):
    store = app.state.store
    try:
        async with app.state.capacity:
            if cancelled.is_set():
                store.update(run_id, "cancelled")
                return
            provider = BaseballDemo() if demo else ResponsesProvider()
            search = Search(provider, app.state.detectors,
                            progress=lambda state: store.update(run_id, "running", progress=state),
                            cancelled=cancelled)
            result = await search.run(text, sample=sample, requirements=requirements)
            state = "cancelled" if result["stop_reason"] == "cancelled" else "complete"
            store.update(run_id, state, result=result)
    except asyncio.CancelledError:
        store.update(run_id, "interrupted")
        raise
    except Exception:
        store.update(run_id, "error")
    finally:
        app.state.jobs.pop(run_id, None)


def start(request, text, format, sample="", requirements="", *, demo=False):
    if len(request.app.state.jobs) >= 4:
        raise HTTPException(429, "The run queue is full.")
    run_id = request.app.state.store.insert(request.state.owner, format)
    cancelled = asyncio.Event()
    task = asyncio.create_task(execute(request.app, run_id, text, sample, requirements, demo, cancelled))
    request.app.state.jobs[run_id] = task, cancelled
    return RedirectResponse(f"/runs/{run_id}", status_code=303)


@app.post("/runs")
async def create_run(request: Request, source: Annotated[str, Form()] = "",
                     format: Annotated[str, Form()] = "text", sample: Annotated[str, Form()] = "",
                     requirements: Annotated[str, Form()] = "", consent: Annotated[bool, Form()] = False,
                     file: Annotated[UploadFile | None, File()] = None):
    original = source
    try:
        if format not in {"text", "markdown"}:
            raise ValueError("Choose plain text or Markdown.")
        if file and file.filename:
            suffix = Path(file.filename).suffix.lower()
            if suffix not in {".txt", ".md"}:
                raise ValueError("Upload a .txt or .md file.")
            if source.strip():
                raise ValueError("Choose either pasted text or a file.")
            raw = await file.read(MAX_BYTES + 1)
            if len(raw) > MAX_BYTES:
                raise ValueError("The document exceeds 128 KiB.")
            source = raw.decode("utf-8")
            format = "markdown" if suffix == ".md" else "text"
        else:
            # Browsers normalize textarea line endings during form submission.
            source = source.replace("\r\n", "\n")
        if len(sample.encode()) > 24_000 or len(requirements.encode()) > 8_000:
            raise ValueError("The sample or must-preserve instructions are too long.")
        validate_source(source)
        if not consent:
            raise ValueError("Allow hosted processing to run generation and fidelity review.")
        if not os.environ.get("OPENAI_API_KEY"):
            raise ValueError("This installation needs OPENAI_API_KEY for custom documents. The baseball walkthrough is available.")
    except UnicodeDecodeError:
        error = "The uploaded file is not valid UTF-8."
    except ValueError as exc:
        error = str(exc)
    else:
        return start(request, source, format, sample, requirements)
    finally:
        if file:
            await file.close()
    return page(request, {"error": error, "source": original, "format": format, "requirements": requirements,
                          "sample": sample}, status=422)


@app.post("/demo")
async def demo(request: Request):
    return start(request, BASEBALL, "text", demo=True)


def load_run(request, run_id):
    return request.app.state.store.get(run_id, request.state.owner)


@app.get("/runs/{run_id}", response_class=HTMLResponse)
async def view(request: Request, run_id: str):
    return page(request, {"run": load_run(request, run_id)})


@app.get("/runs/{run_id}/panel", response_class=HTMLResponse)
async def panel(request: Request, run_id: str):
    return templates.TemplateResponse(request=request, name="run.html", context={"run": load_run(request, run_id)})


@app.get("/runs/{run_id}/report")
async def report(request: Request, run_id: str):
    run = load_run(request, run_id)
    if run["result"] is None:
        raise HTTPException(409, "This run has no report.")
    return JSONResponse(run["result"], headers={"Content-Disposition": 'attachment; filename="darwinwrite-report.json"'})


@app.get("/runs/{run_id}/download")
async def download(request: Request, run_id: str):
    run = load_run(request, run_id)
    if run["result"] is None:
        raise HTTPException(409, "This run has no output.")
    ext = "md" if run["format"] == "markdown" else "txt"
    return Response(run["result"]["text"], media_type="text/plain", headers={
        "Content-Disposition": f'attachment; filename="darwinwrite-draft.{ext}"',
    })


@app.post("/runs/{run_id}/cancel")
async def cancel(request: Request, run_id: str):
    load_run(request, run_id)
    job = request.app.state.jobs.get(run_id)
    if job:
        _, event = job
        event.set()
    return RedirectResponse(f"/runs/{run_id}", status_code=303)


@app.post("/runs/{run_id}/delete")
async def delete(request: Request, run_id: str):
    load_run(request, run_id)
    job = request.app.state.jobs.get(run_id)
    if job:
        task, event = job
        event.set()
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        request.app.state.jobs.pop(run_id, None)
    request.app.state.store.delete(run_id, request.state.owner)
    return RedirectResponse("/", status_code=303)
