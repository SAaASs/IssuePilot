import logging
import os
from html.parser import HTMLParser
from pathlib import Path
from contextlib import asynccontextmanager
from datetime import datetime
from typing import Literal
from uuid import UUID

import psycopg
import requests
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from github_issues import repository_name
from . import db, health

log = logging.getLogger(__name__)
Label = Literal["bug", "feature", "question"]
Status = Literal["queued", "running", "completed", "failed", "cancelled"]


class RepoInput(BaseModel):
    url: str = Field(max_length=400)

    @field_validator("url")
    @classmethod
    def github_url(cls, value):
        return "https://github.com/" + repository_name(value)


class Repository(BaseModel):
    id: int
    name: str
    url: str
    created_at: datetime
    synced_at: datetime | None
    issues_count: int
    docs_count: int
    bugs: int
    features: int
    questions: int
    sync_task_id: UUID | None
    sync_status: Status | None


class Analyze(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    repository_id: int = Field(gt=0)
    issue_number: int | None = Field(default=None, gt=0)
    title: str = Field(default="", max_length=500)
    body: str = Field(default="", max_length=65536)

    @model_validator(mode="after")
    def one_input(self):
        if bool(self.issue_number) == bool(self.title or self.body):
            raise ValueError("Выберите Issue или введите описание проблемы")
        return self


class Task(BaseModel):
    id: UUID
    repository_id: int
    kind: Literal["sync", "analyze"]
    status: Status
    stage: str
    progress: int
    error: str | None
    result: dict | None
    cancel_requested: bool
    created_at: datetime
    updated_at: datetime


class Issue(BaseModel):
    number: int
    title: str
    url: str
    state: Literal["open","closed"]
    label: Label
    confidence: float
    resolution: str | None
    linked_pr: str | None
    updated_at: datetime


class IssuePage(BaseModel):
    items: list[Issue]
    total: int
    page: int
    page_size: int


class GitHubPage(HTMLParser):
    def __init__(self):
        super().__init__()
        self.metadata = {}

    def handle_starttag(self, tag, attrs):
        if tag == "meta":
            fields = dict(attrs)
            self.metadata[fields.get("name")] = fields.get("content")


def public_page(name):
    response = requests.get(f"https://github.com/{name}", timeout=(4, 12))
    if response.status_code == 404:
        raise HTTPException(422, "Публичный репозиторий не найден")
    response.raise_for_status()
    canonical = repository_name(response.url).lower()
    page = GitHubPage()
    page.feed(response.text)
    if (page.metadata.get("octolytics-dimension-repository_public") != "true"
            or (page.metadata.get("octolytics-dimension-repository_nwo") or "").lower() != canonical):
        raise HTTPException(429, "Лимит GitHub API исчерпан. Подтвердить публичность по странице GitHub не удалось.")
    return canonical


def public_name(url):
    name = repository_name(url)
    try:
        token = os.getenv("GITHUB_TOKEN")
        endpoint = f"https://api.github.com/repos/{name}"
        headers = {"Authorization": f"Bearer {token}"} if token else {}
        res = requests.get(endpoint, headers=headers, timeout=(4, 10))
        if token and res.status_code in (401, 403, 404, 429):
            res = requests.get(endpoint, timeout=(4, 10))
        if res.status_code == 429 or (res.status_code == 403 and (
                res.headers.get("X-RateLimit-Remaining") == "0" or "rate limit" in res.text.lower())):
            log.info("Checking public GitHub page for %s after API rate limit", name)
            return public_page(name)
        if res.status_code == 404:
            raise HTTPException(422, "Публичный репозиторий не найден")
        res.raise_for_status()
        data = res.json()
        if data["private"]:
            raise HTTPException(422, "Требуется публичный репозиторий")
        return repository_name(data["html_url"]).lower()
    except (requests.RequestException, KeyError, ValueError) as exc:
        log.warning("GitHub repository lookup failed: %s", exc)
        raise HTTPException(502, "Не удалось проверить репозиторий через GitHub API") from exc


@asynccontextmanager
async def lifespan(app):
    db.initialize()
    yield


app = FastAPI(title="IssuePilot", version="1.0", lifespan=lifespan)


@app.exception_handler(psycopg.OperationalError)
async def unavailable(request: Request, exc):
    log.exception("PostgreSQL unavailable")
    return JSONResponse({"detail":"PostgreSQL недоступен"}, status_code=503)


def required(row, message):
    if row is None:
        raise HTTPException(404, message)
    return row


@app.get("/api/health", response_model=list[health.Check])
def diagnostics():
    return health.inspect()


def preflight(kind):
    errors = [f"{c.name} — {c.detail}" for c in health.inspect(kind) if not c.ok]
    if errors:
        raise HTTPException(503, " ".join(errors))


@app.post("/api/repositories", response_model=Repository, status_code=201)
def add_repository(data: RepoInput):
    name = public_name(data.url)
    with db.connect() as conn:
        conn.execute("INSERT INTO repositories(name,url) VALUES(%s,%s) ON CONFLICT(name) DO NOTHING",
                     (name, f"https://github.com/{name}"))
        return conn.execute(db.REPOSITORIES + " WHERE r.name=%s", (name,)).fetchone()


@app.get("/api/repositories", response_model=list[Repository])
def repositories():
    with db.connect() as conn:
        return conn.execute(db.REPOSITORIES + " ORDER BY r.created_at DESC").fetchall()


@app.get("/api/repositories/{rid}", response_model=Repository)
def repository(rid: int):
    with db.connect() as conn:
        return required(conn.execute(db.REPOSITORIES+" WHERE r.id=%s",(rid,)).fetchone(),"Репозиторий не найден")


@app.post("/api/repositories/{rid}/sync", response_model=Task, status_code=202)
def sync(rid: int):
    repo = repository(rid)
    if repo["sync_status"] in ("running", "queued"):
        return task(repo["sync_task_id"])
    preflight("sync")
    with db.connect() as conn:
        try:
            return db.enqueue(conn, rid, "sync", {})
        except KeyError as exc:
            raise HTTPException(404,"Репозиторий не найден") from exc


@app.get("/api/repositories/{rid}/issues", response_model=IssuePage)
def issues(rid: int, page: int=Query(1,ge=1), page_size: int=Query(20,ge=1,le=100),
           q: str=Query("",max_length=250), label: Label | None=None, state: Literal["open","closed"] | None=None):
    with db.connect() as conn:
        repo = required(conn.execute("SELECT active_slot FROM repositories WHERE id=%s",(rid,)).fetchone(),"Репозиторий не найден")
        where = " WHERE repository_id=%s AND slot=%s"
        args = [rid,repo["active_slot"]]
        for field, value in (("label",label),("state",state)):
            if value:
                where += f" AND {field}=%s"
                args.append(value)
        if q:
            where += " AND (strpos(lower(title),lower(%s))>0 OR number::text=%s)"
            args.extend([q,q.lstrip("#")])
        total = conn.execute("SELECT count(*) AS n FROM issues"+where,args).fetchone()["n"]
        rows = conn.execute("SELECT number,title,url,state,label,confidence,resolution,linked_pr,updated_at FROM issues"+
                            where+" ORDER BY updated_at DESC,number DESC LIMIT %s OFFSET %s",
                            [*args,page_size,(page-1)*page_size]).fetchall()
        return IssuePage(items=rows,total=total,page=page,page_size=page_size)


@app.post("/api/analyze", response_model=Task, status_code=202)
def analyze(data: Analyze):
    if not data.issue_number and not repository(data.repository_id)["synced_at"]:
        raise HTTPException(409, "Сначала завершите индексацию репозитория")
    if data.issue_number:
        with db.connect() as conn:
            required(conn.execute("SELECT 1 FROM issues i JOIN repositories r ON r.id=i.repository_id AND r.active_slot=i.slot "
                                  "WHERE r.id=%s AND i.number=%s",(data.repository_id,data.issue_number)).fetchone(),
                     "Issue не найден в выбранном репозитории")
    preflight("analyze")
    with db.connect() as conn:
        try:
            return db.enqueue(conn,data.repository_id,"analyze",data.model_dump(exclude={"repository_id"}))
        except KeyError as exc:
            raise HTTPException(404,"Репозиторий не найден") from exc
        except ValueError as exc:
            raise HTTPException(409,str(exc)) from exc


@app.get("/api/tasks", response_model=list[Task])
def tasks(limit:int=Query(30,ge=1,le=100)):
    with db.connect() as conn:
        return conn.execute(f"SELECT {db.TASK_FIELDS} FROM tasks ORDER BY created_at DESC LIMIT %s",(limit,)).fetchall()


@app.get("/api/tasks/{task_id}", response_model=Task)
def task(task_id: UUID):
    with db.connect() as conn:
        return required(conn.execute(f"SELECT {db.TASK_FIELDS} FROM tasks WHERE id=%s",(task_id,)).fetchone(),"Задача не найдена")


@app.post("/api/tasks/{task_id}/cancel", response_model=Task)
def cancel(task_id: UUID):
    with db.connect() as conn:
        return required(db.cancel(conn,task_id),"Задача не найдена")


dist = Path(__file__).resolve().parents[1] / "frontend" / "dist"
if dist.is_dir():
    app.mount("/", StaticFiles(directory=dist, html=True), name="frontend")
