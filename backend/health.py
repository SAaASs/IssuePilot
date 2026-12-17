"""Lightweight readiness checks. Never load model weights in the API process."""
import os
from pathlib import Path

import psycopg
import requests
from pydantic import BaseModel

from issue_classifier import DEFAULT_CHECKPOINT
from . import db
from .worker import LOCK


class Check(BaseModel):
    name: str
    ok: bool
    detail: str


def github():
    token = os.getenv("GITHUB_TOKEN", "").strip()
    if not token:
        return "Задайте GITHUB_TOKEN в .env и перезапустите API и worker."
    response = requests.post("https://api.github.com/graphql",
                             headers={"Authorization": f"Bearer {token}"},
                             json={"query": "{rateLimit{remaining}}"}, timeout=(3, 5))
    if response.status_code == 401:
        return "GitHub отклонил токен (401). Обновите GITHUB_TOKEN и перезапустите API и worker."
    if response.status_code in (403, 429):
        return "Проверьте права токена и лимиты GitHub API."
    response.raise_for_status()
    body = response.json()
    if body.get("errors") or not body.get("data"):
        return "GitHub GraphQL отклонил запрос. Проверьте права и лимиты."
    if not body["data"]["rateLimit"]["remaining"]:
        return "Лимит GitHub GraphQL исчерпан."


def qdrant():
    url = os.getenv("QDRANT_URL", "http://localhost:6333").rstrip("/")
    response = requests.get(url + "/collections", timeout=(2, 4))
    response.raise_for_status()
    if not isinstance(response.json()["result"]["collections"], list):
        return "Не удалось получить список коллекций."


def ollama():
    url = os.getenv("OLLAMA_URL", "http://localhost:11434").rstrip("/")
    model = os.getenv("ISSUEPILOT_OLLAMA_MODEL", "glm-4.7-flash")
    response = requests.get(url + "/api/tags", timeout=(2, 4))
    response.raise_for_status()
    if not any(item["name"].removesuffix(":latest") == model.removesuffix(":latest")
               for item in response.json()["models"]):
        return f"Загрузите модель командой ollama pull {model}"


def classifier():
    root = Path(os.getenv("ISSUEPILOT_CLASSIFIER_PATH") or DEFAULT_CHECKPOINT)
    for name in ("config.json", "model.safetensors", "tokenizer.json"):
        if not (root / name).is_file() or not (root / name).stat().st_size:
            return f"В checkpoint отсутствует файл {name}."


def weights(model):
    from huggingface_hub import try_to_load_from_cache
    for file in ("model.safetensors", "pytorch_model.bin"):
        local = try_to_load_from_cache(model, file)
        if isinstance(local, str) and Path(local).is_file():
            return
    return f"Нет локальных весов {model}. При первом запуске потребуется доступ к Hugging Face."


def database():
    try:
        with db.connect() as conn:
            running = conn.execute("""SELECT EXISTS (SELECT FROM pg_locks WHERE locktype='advisory'
                AND database=(SELECT oid FROM pg_database WHERE datname=current_database())
                AND classid=0 AND objid=%s AND objsubid=1 AND granted) AS running""", (LOCK,)).fetchone()["running"]
        return [Check(name="PostgreSQL", ok=True, detail="Подключено"),
                Check(name="Worker", ok=running, detail="Запущен" if running else "Запустите backend.worker.")]
    except psycopg.Error:
        return [Check(name="PostgreSQL", ok=False, detail="Проверьте PostgreSQL и DATABASE_URL.")]


def inspect(kind=None):
    checks = database()
    probes = [("Qdrant", qdrant, "Проверьте контейнер Qdrant и QDRANT_URL."),
              ("XLM-RoBERTa", classifier, "Проверьте checkpoint классификатора.")]
    if kind != "analyze":
        probes.append(("GitHub", github, "Проверьте подключение к GitHub API."))
    if kind != "sync":
        probes.append(("Ollama", ollama, "Запустите ollama serve и проверьте OLLAMA_URL."))
    if kind is None:
        for model in ("BAAI/bge-m3", "BAAI/bge-reranker-v2-m3"):
            probes.append((model, lambda m=model: weights(m), "Не удалось проверить кеш модели."))
    for name, probe, hint in probes:
        try:
            problem = probe()
        except (requests.RequestException, OSError, ValueError, KeyError, TypeError, AttributeError, ImportError):
            problem = hint
        checks.append(Check(name=name, ok=not problem, detail=problem or
                            ("Файлы найдены" if name.startswith(("BAAI/", "XLM")) else "Доступен")))
    return checks
