import os
from uuid import uuid4

import psycopg
from dotenv import load_dotenv
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

load_dotenv()


def connect(*, autocommit=False):
    return psycopg.connect(os.getenv("DATABASE_URL", "postgresql://localhost/issuepilot"),
                           connect_timeout=5, row_factory=dict_row, autocommit=autocommit,
                           options="-c search_path=issuepilot,public")


def initialize():
    with connect() as db:
        db.execute("SELECT pg_advisory_xact_lock(78190341)")
        db.execute("""
          CREATE SCHEMA IF NOT EXISTS issuepilot;
          CREATE TABLE IF NOT EXISTS repositories (
            id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
            name text UNIQUE NOT NULL, url text NOT NULL, active_slot smallint,
            created_at timestamptz NOT NULL DEFAULT now(), synced_at timestamptz,
            docs_count integer NOT NULL DEFAULT 0);
          CREATE TABLE IF NOT EXISTS issues (
            repository_id bigint NOT NULL REFERENCES repositories, slot smallint NOT NULL, number integer NOT NULL,
            title text NOT NULL, body text NOT NULL, url text NOT NULL, state text NOT NULL, label text NOT NULL,
            confidence double precision NOT NULL, resolution text, linked_pr text, updated_at timestamptz NOT NULL,
            PRIMARY KEY(repository_id,slot,number));
          CREATE TABLE IF NOT EXISTS tasks (
            id uuid PRIMARY KEY, repository_id bigint NOT NULL REFERENCES repositories, kind text NOT NULL,
            status text NOT NULL DEFAULT 'queued', stage text NOT NULL DEFAULT 'В очереди', progress integer NOT NULL DEFAULT 0,
            input jsonb NOT NULL, result jsonb, error text, cancel_requested boolean NOT NULL DEFAULT false,
            pid integer, birth double precision, host text,
            created_at timestamptz NOT NULL DEFAULT now(), updated_at timestamptz NOT NULL DEFAULT now());
          CREATE UNIQUE INDEX IF NOT EXISTS one_sync ON tasks(repository_id)
            WHERE kind='sync' AND status IN ('queued','running');
          CREATE INDEX IF NOT EXISTS task_queue ON tasks(status,created_at);
        """)


REPOSITORIES = """
 SELECT r.*, counts.issues_count, counts.bugs, counts.features, counts.questions,
        recent.id AS sync_task_id, recent.status AS sync_status
 FROM repositories r
 CROSS JOIN LATERAL (SELECT count(*) AS issues_count, count(*) FILTER(WHERE label='bug') AS bugs,
       count(*) FILTER(WHERE label='feature') AS features, count(*) FILTER(WHERE label='question') AS questions
       FROM issues WHERE repository_id=r.id AND slot=r.active_slot) counts
 LEFT JOIN LATERAL (SELECT id,status FROM tasks WHERE repository_id=r.id AND kind='sync'
                    ORDER BY created_at DESC LIMIT 1) recent ON true
"""
TASK_FIELDS = "id,repository_id,kind,status,stage,progress,result,error,cancel_requested,created_at,updated_at"


def enqueue(db, rid, kind, payload):
    # Serialize enqueue with cancellation and parallel HTTP requests for this repository.
    repo = db.execute("SELECT id,active_slot FROM repositories WHERE id=%s FOR UPDATE", (rid,)).fetchone()
    if not repo:
        raise KeyError("Репозиторий не найден")
    if kind == "sync":
        active = db.execute(f"SELECT {TASK_FIELDS} FROM tasks WHERE repository_id=%s AND kind='sync' "
                            "AND status IN ('queued','running')", (rid,)).fetchone()
        if active:
            return active
    elif repo["active_slot"] is None:
        raise ValueError("Сначала завершите индексацию репозитория")
    return db.execute(f"INSERT INTO tasks(id,repository_id,kind,input) VALUES(%s,%s,%s,%s) RETURNING {TASK_FIELDS}",
                      (uuid4(), rid, kind, Jsonb(payload))).fetchone()


def cancel(db, task_id):
    return db.execute(f"""UPDATE tasks SET
      cancel_requested=CASE WHEN status IN ('queued','running') THEN true ELSE cancel_requested END,
      stage=CASE WHEN status='queued' THEN 'Отменено' ELSE stage END,
      status=CASE WHEN status='queued' THEN 'cancelled' ELSE status END, updated_at=now()
      WHERE id=%s RETURNING {TASK_FIELDS}""", (task_id,)).fetchone()


def collections(rid, slot):
    prefix = f"issuepilot_web_{int(rid)}_{int(slot)}"
    return {key: f"{prefix}_{key}" for key in ("docs", "resolved", "unconfirmed", "solutions")}
