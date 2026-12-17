"""Single-GPU dispatcher. PostgreSQL owns queue order and the cross-worker lock."""
import json
import logging
import os
import signal
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import psutil
import requests
from psycopg.types.json import Jsonb

from . import db

LOCK = 78190342
log = logging.getLogger("issuepilot.worker")


class Cancelled(Exception):
    pass


def contain_windows(proc):
    import win32job
    job = win32job.CreateJobObject(None,"")
    info = win32job.QueryInformationJobObject(job,win32job.JobObjectExtendedLimitInformation)
    info["BasicLimitInformation"]["LimitFlags"] |= win32job.JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
    win32job.SetInformationJobObject(job,win32job.JobObjectExtendedLimitInformation,info)
    win32job.AssignProcessToJobObject(job,int(proc._handle))
    return job


def stop_group(pid):
    if os.name!="nt":
        try:
            os.killpg(pid,signal.SIGKILL)
        except ProcessLookupError:
            pass


def run_phase(conn, task, phase):
    labels = {"classify":("Загрузка и классификация Issues",5),"index":("Индексация документации",35),
              "analyze":("Подготовка анализа",5)}
    with tempfile.TemporaryDirectory(prefix="issuepilot-") as directory:
        output = Path(directory)/"result.json"
        with (Path(directory)/"phase.log").open("w+b") as trace:
            flags = 0
            if os.name == "nt":
                # The venv launcher can spawn Python before it reads our stdin gate.
                # Assign it to the kill-on-close job before its first instruction.
                from win32con import CREATE_SUSPENDED
                flags = CREATE_SUSPENDED
            proc = subprocess.Popen([sys.executable,"-m","backend.jobs",str(task["id"]),phase,str(output)],
                    creationflags=flags,
                    stdin=subprocess.PIPE,stdout=trace,stderr=trace,start_new_session=os.name!="nt",
                    env={**os.environ,"PYTHONIOENCODING":"utf-8"})
            job = None
            try:
                if os.name=="nt":
                    job = contain_windows(proc)
                    psutil.Process(proc.pid).resume()
                conn.execute("UPDATE tasks SET stage=%s,progress=%s,pid=%s,birth=%s,host=%s,updated_at=now() WHERE id=%s",
                             (*labels[phase],proc.pid,psutil.Process(proc.pid).create_time(),socket.gethostname(),task["id"]))
                proc.stdin.write(b"start\n")
                proc.stdin.close()
                while proc.poll() is None:
                    check = conn.execute("SELECT cancel_requested FROM tasks WHERE id=%s",(task["id"],)).fetchone()
                    if check["cancel_requested"]:
                        raise Cancelled()
                    time.sleep(.4)
                if proc.returncode:
                    trace.seek(max(0,trace.seek(0,2)-3500))
                    lines = trace.read().decode("utf-8","replace").strip().splitlines()
                    raise RuntimeError(lines[-1][:1200] if lines else f"{phase}: exit {proc.returncode}")
                return json.loads(output.read_text(encoding="utf-8"))
            finally:
                if job:
                    job.Close()
                else:
                    stop_group(proc.pid)
                if proc.poll() is None:
                    proc.kill()
                proc.wait()
                if not proc.stdin.closed:
                    proc.stdin.close()


def unload_if_generating(task):
    if task["stage"]=="Генерация Ollama":
        try:
            requests.post(os.getenv("OLLAMA_URL","http://localhost:11434").rstrip("/")+"/api/generate",
                          json={"model":os.getenv("ISSUEPILOT_OLLAMA_MODEL","glm-4.7-flash"),"keep_alive":0},
                          timeout=120).raise_for_status()
        except requests.RequestException:
            log.exception("Ollama unload request failed")


def recover(conn):
    for row in conn.execute("SELECT * FROM tasks WHERE status='running'").fetchall():
        if row["pid"] and row["host"]==socket.gethostname() and os.name!="nt":
            # The root can have exited while its process group still has children.
            if not psutil.pid_exists(row["pid"]) or psutil.Process(row["pid"]).create_time()==row["birth"]:
                stop_group(row["pid"])
        unload_if_generating(row)
        conn.execute("""UPDATE tasks SET status=CASE WHEN cancel_requested THEN 'cancelled' ELSE 'queued' END,
          stage=CASE WHEN cancel_requested THEN 'Отменено' ELSE 'Восстановлено после перезапуска' END,
          progress=0,pid=NULL,birth=NULL,updated_at=now() WHERE id=%s""",(row["id"],))


def process_next(conn, execute=run_phase):
    task = conn.execute("""UPDATE tasks SET status='running',updated_at=now() WHERE id=(
      SELECT id FROM tasks WHERE status='queued' ORDER BY created_at,id FOR UPDATE SKIP LOCKED LIMIT 1)
      RETURNING *""").fetchone()
    if not task:
        return False
    log.info("Starting %s %s",task["kind"],task["id"])
    try:
        phases = ("classify","index") if task["kind"]=="sync" else ("analyze",)
        for phase in phases:
            result = execute(conn,task,phase)
        with conn.transaction():
            row = conn.execute("SELECT cancel_requested FROM tasks WHERE id=%s FOR UPDATE",(task["id"],)).fetchone()
            if row["cancel_requested"]:
                raise Cancelled()
            if task["kind"]=="sync":
                conn.execute("UPDATE repositories SET active_slot=%s,docs_count=%s,synced_at=now() WHERE id=%s",
                             (result["slot"],result["docs_count"],task["repository_id"]))
            conn.execute("UPDATE tasks SET status='completed',stage='Завершено',progress=100,result=%s,pid=NULL,updated_at=now() WHERE id=%s",
                         (Jsonb(result),task["id"]))
    except Exception as exc:
        row = conn.execute("SELECT stage,cancel_requested FROM tasks WHERE id=%s",(task["id"],)).fetchone()
        unload_if_generating(row)
        cancelled = row["cancel_requested"] or isinstance(exc,Cancelled)
        if not cancelled:
            log.exception("Job %s failed",task["id"])
        conn.execute("UPDATE tasks SET status=%s,stage=%s,error=%s,pid=NULL,updated_at=now() WHERE id=%s",
                     ("cancelled" if cancelled else "failed","Отменено" if cancelled else "Ошибка",
                      None if cancelled else str(exc),task["id"]))
    return True


def main():
    logging.basicConfig(level=logging.INFO,format="%(asctime)s %(levelname)s %(message)s")
    db.initialize()
    while True:
        try:
            with db.connect(autocommit=True) as conn:
                conn.execute("SELECT pg_advisory_lock(%s)",(LOCK,))
                recover(conn)
                while True:
                    if not process_next(conn):
                        time.sleep(1)
        except KeyboardInterrupt:
            return
        except Exception:
            log.exception("Worker connection interrupted; retrying")
            time.sleep(3)


if __name__=="__main__":
    main()
