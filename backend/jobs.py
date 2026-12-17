"""Job phases run in disposable processes. Never import ML models into the HTTP server."""
import base64
import hashlib
import json
import os
import sys
import uuid
from itertools import islice
from pathlib import PurePosixPath
from urllib.parse import quote

import requests

from github_issues import github_request
from issue_solutions import rest_pages
from . import db


def api_json(session, url):
    return github_request(lambda: session.get(url, timeout=(5, 60))).json()


def public_session(name):
    base = f"https://api.github.com/repos/{name}"
    token = os.getenv("GITHUB_TOKEN")
    if not token:
        raise ValueError("Для индексации закрывающих PR задайте GITHUB_TOKEN")
    session = requests.Session()
    session.headers["User-Agent"] = "IssuePilot-Web"
    session.headers["Authorization"] = f"Bearer {token}"
    try:
        info = api_json(session, base)
        if info["private"] or info["full_name"].lower() != name:
            raise ValueError("Репозиторий стал приватным или был переименован")
    except Exception as exc:
        session.close()
        if isinstance(exc, requests.HTTPError) and exc.response is not None and exc.response.status_code == 401:
            raise ValueError("GitHub отклонил GITHUB_TOKEN (401). Обновите токен в .env и перезапустите API и worker.") from exc
        raise
    return session, base, info


def phase_classify(task, repo, slot):
    from issue_classifier import IssueClassifier
    session, base, _ = public_session(repo["name"])
    with session, db.connect() as conn:
        conn.execute("DELETE FROM issues WHERE repository_id=%s AND slot=%s",(repo["id"],slot))
        classifier = IssueClassifier()
        iterator = (row for row in rest_pages(session, base+"/issues?state=all&sort=created&direction=asc") if "pull_request" not in row)
        total = 0
        while batch := list(islice(iterator, 16)):
            for row, pred in zip(batch, classifier.predict_batch(batch), strict=True):
                conn.execute("""INSERT INTO issues(repository_id,slot,number,title,body,url,state,label,confidence,updated_at)
                  VALUES(%s,%s,%s,%s,%s,%s,%s,%s,%s,%s) ON CONFLICT(repository_id,slot,number) DO UPDATE SET
                  title=excluded.title, body=excluded.body,state=excluded.state,label=excluded.label,
                  confidence=excluded.confidence,updated_at=excluded.updated_at""",
                  (repo["id"],slot,row["number"],row["title"],row["body"] or "",row["html_url"],row["state"],
                   pred["predicted_label"],pred["confidence"],row["updated_at"]))
            total += len(batch)
            conn.execute("UPDATE tasks SET stage=%s,updated_at=now() WHERE id=%s",(f"Классифицировано Issues: {total}",task["id"]))
            conn.commit()
    return {"issues": total}


def document_blobs(session, base, revision):
    """Walk the pinned tree, visiting only root README and documentation directories."""
    root = api_json(session, base+"/git/commits/"+revision)["tree"]["sha"]
    pending = [("",root)]
    while pending:
        prefix, sha = pending.pop()
        tree = api_json(session, base+"/git/trees/"+sha)
        if tree.get("truncated"):
            raise RuntimeError("GitHub вернул неполное дерево документации")
        for item in tree["tree"]:
            name = item["path"]
            path = prefix+name
            if item["type"]=="tree" and (prefix or name.lower() in {"doc","docs","documentation"}):
                pending.append((path+"/",item["sha"]))
            if item["type"]!="blob" or item["mode"]=="120000":
                continue
            if not (prefix or PurePosixPath(name).stem.lower()=="readme"):
                continue
            if PurePosixPath(name).suffix.lower() not in {".md",".mdx",".rst"}:
                continue
            blob = api_json(session, base+"/git/blobs/"+item["sha"])
            if blob.get("encoding")!="base64":
                raise ValueError(f"GitHub не вернул содержимое {path}")
            yield path, base64.b64decode(blob["content"]).decode("utf-8-sig",errors="replace")


def index_docs(session, base, repo, branch, collection, client, dense, bm25):
    from index_github_issues import stored_points, upload
    from index_langchain_docs_v2 import chunk_section, read_frontmatter, UPLOAD_BATCH_SIZE
    revision = api_json(session,base+"/commits/"+quote(branch,safe=""))["sha"]
    existing = stored_points(client,collection,repo,dense.get_sentence_embedding_dimension())
    batch = []
    count = 0
    for path, raw in document_blobs(session, base, revision):
        body, meta = read_frontmatter(raw)
        if not body.strip():
            continue
        count += 1
        title = str(meta.get("title") or PurePosixPath(path).name)
        for i, text in enumerate(chunk_section(title,path,body,dense.tokenizer)):
            pid = str(uuid.uuid5(uuid.NAMESPACE_URL,f"{repo}/docs/{path}/{i}"))
            payload = dict(repository_key=repo,source=path,source_url=f"https://github.com/{repo}/blob/{revision}/{quote(path)}",
                           title=title,section=path,text=text,evidence_type="documentation")
            payload["fingerprint"] = hashlib.sha256(json.dumps(payload,sort_keys=True).encode()).hexdigest()
            if existing.pop(pid,None) != payload["fingerprint"]:
                batch.append((pid,payload))
            if len(batch)>=UPLOAD_BATCH_SIZE:
                upload(client,collection,batch,dense,bm25)
                batch.clear()
    if batch:
        upload(client,collection,batch,dense,bm25)
    stale = list(existing)
    for start in range(0,len(stale),128):
        client.delete(collection,stale[start:start+128],wait=True)
    return count


def phase_index(task, repo, slot):
    from fastembed import SparseTextEmbedding
    from qdrant_client import QdrantClient
    from sentence_transformers import SentenceTransformer
    from index_github_issues import COLLECTIONS, SOLUTIONS, DENSE_MODEL, SPARSE_MODEL, sync
    from index_langchain_docs_v2 import MODEL_MAX_TOKENS
    session, base, info = public_session(repo["name"])
    names = db.collections(repo["id"],slot)
    client = QdrantClient(url=os.getenv("QDRANT_URL","http://localhost:6333"),timeout=120)
    try:
        client.get_collections()
        dense = SentenceTransformer(DENSE_MODEL)
        dense.max_seq_length = MODEL_MAX_TOKENS
        sparse = SparseTextEmbedding(model_name=SPARSE_MODEL,language="english")
        with session, db.connect() as conn:
            docs = index_docs(session,base,repo["name"],info["default_branch"],names["docs"],client,dense,sparse)
            conn.execute("UPDATE tasks SET stage='Индексация Issues и PR', progress=65,updated_at=now() WHERE id=%s",(task["id"],))
            conn.commit()
            closed = conn.execute("SELECT count(*) AS n FROM issues WHERE repository_id=%s AND slot=%s AND state='closed'",
                                  (repo["id"], slot)).fetchone()["n"]
            processed = 0
            def observed(issue, resolution, pr):
                nonlocal processed
                conn.execute("UPDATE issues SET resolution=%s,linked_pr=%s WHERE repository_id=%s AND slot=%s AND number=%s",
                             (resolution,pr,repo["id"],slot,issue["number"]))
                processed += 1
                if processed % 10 == 0:
                    percent = 65 + min(34, 34 * processed // max(1, closed))
                    conn.execute("UPDATE tasks SET stage=%s,progress=%s,updated_at=now() WHERE id=%s",
                                 (f"Обработано закрытых Issues и связей с PR: {processed}", percent, task["id"]))
                    conn.commit()
            mapping = {COLLECTIONS[key]: names[key] for key in COLLECTIONS}
            counts = sync(session,repo["name"],client,dense,sparse,destinations={**mapping,SOLUTIONS:names["solutions"]},on_issue=observed)
        return dict(docs_count=docs,slot=slot,**counts)
    finally:
        session.close()
        client.close()


def phase_analyze(task, repo):
    from rag_pipeline_sequential import RAGSettings, answer_sequential
    data = task["input"]
    title, body, url = data["title"], data["body"], ""
    if data["issue_number"]:
        with db.connect() as conn:
            row = conn.execute("SELECT title,body,url FROM issues WHERE repository_id=%s AND slot=%s AND number=%s",
                               (repo["id"],repo["active_slot"],data["issue_number"])).fetchone()
        if not row:
            raise ValueError("Issue отсутствует в опубликованной версии")
        title,body,url = row["title"],row["body"],row["url"]
    names = db.collections(repo["id"],repo["active_slot"])
    cfg = RAGSettings(repository=repo["name"], collection=names["docs"],issue_collection=names["resolved"],
                      top_k=10, max_per_document=3, max_context_chars=17000,
                      solution_collection=names["solutions"], model=os.getenv("ISSUEPILOT_OLLAMA_MODEL",RAGSettings.model),
                      qdrant_url=os.getenv("QDRANT_URL",RAGSettings.qdrant_url),ollama_url=os.getenv("OLLAMA_URL",RAGSettings.ollama_url))
    def progress(stage):
        labels = {"classify":("Классификация Issue",10),"retrieve":("Гибридный поиск",40),"generate":("Генерация Ollama",75)}
        with db.connect() as conn:
            conn.execute("UPDATE tasks SET stage=%s,progress=%s,updated_at=now() WHERE id=%s",(*labels[stage],task["id"]))
    return answer_sequential(cfg,title or body,issue_title=title,issue_body=body,issue_url=url,on_stage=progress).to_dict()


def main():
    # Supervisor persists the PID and attaches process containment before opening the gate.
    if sys.stdin.readline().strip() != "start":
        return
    task_id, phase, output = sys.argv[1:]
    with db.connect() as conn:
        task = conn.execute("SELECT * FROM tasks WHERE id=%s",(task_id,)).fetchone()
        repo = conn.execute("SELECT * FROM repositories WHERE id=%s",(task["repository_id"],)).fetchone()
    slot = 1 if repo["active_slot"]==0 else 0
    if phase=="classify":
        result = phase_classify(task,repo,slot)
    elif phase=="index":
        result = phase_index(task,repo,slot)
    elif phase=="analyze":
        result = phase_analyze(task,repo)
    else:
        raise ValueError("Unknown job phase")
    with open(output,"w",encoding="utf-8") as stream:
        json.dump(result,stream,ensure_ascii=False)


if __name__=="__main__":
    main()
