"""Use ISSUEPILOT_TEST_ADMIN_DSN to run integration tests in a fresh PostgreSQL database."""
import os
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import Mock, patch

import psutil
import psycopg
import requests
from fastapi.testclient import TestClient
from psycopg import sql
from psycopg.conninfo import conninfo_to_dict, make_conninfo
from qdrant_client import QdrantClient, models

from . import api, db, jobs, worker
from issue_solutions import solution_id
from hybrid_search_docs import HybridDocumentSearcher
from rag_pipeline import ask_ollama


class ServiceTests(unittest.TestCase):
    def test_preflight_invalid_token_and_offline_services(self):
        with (patch.dict(os.environ, GITHUB_TOKEN="invalid"),
              patch.object(api.health, "database", return_value=[]),
              patch.object(api.health, "classifier", return_value=None),
              patch.object(requests, "get", side_effect=requests.Timeout()),
              patch.object(requests, "post", return_value=Mock(status_code=401)) as post):
            with self.assertRaises(api.HTTPException) as error:
                api.preflight("sync")
            self.assertEqual(error.exception.status_code, 503)
            self.assertIn("401", error.exception.detail)
            self.assertIn("Qdrant", error.exception.detail)
            self.assertNotIn("Ollama", error.exception.detail)
            with self.assertRaises(api.HTTPException) as error:
                api.preflight("analyze")
            self.assertIn("Ollama", error.exception.detail)
            post.assert_called_once()

    def test_missing_ollama_model(self):
        with patch.dict(os.environ, ISSUEPILOT_OLLAMA_MODEL="local"), patch.object(requests, "get") as get:
            get.return_value.json.return_value = {"models": []}
            self.assertIn("ollama pull local", api.health.ollama())
            get.return_value.json.return_value = {"models": [{"name": "local:latest"}]}
            self.assertIsNone(api.health.ollama())

    def test_rate_limit_checks_public_page_without_token(self):
        url = "https://github.com/encode/httpx"
        page = Mock(status_code=200, url=url, text=(
            '<meta name="octolytics-dimension-repository_public" content="true">'
            '<meta name="octolytics-dimension-repository_nwo" content="encode/httpx">'))
        limited = Mock(status_code=403, headers={"X-RateLimit-Remaining":"0"})
        with patch.dict(os.environ, GITHUB_TOKEN="invalid"), patch.object(
                requests, "get", side_effect=[Mock(status_code=401),limited,page]) as get:
            self.assertEqual(api.public_name(url), "encode/httpx")
            self.assertNotIn("headers",get.call_args.kwargs)
        page.text = '<meta name="octolytics-dimension-repository_public" content="false">'
        with patch.object(requests, "get", return_value=page), self.assertRaises(api.HTTPException):
            api.public_page("encode/httpx")

    def test_validation(self):
        for url in ("file:///x", "https://github.com.evil/org/project", "https://github.com/a/b/issues/1"):
            with self.assertRaises(ValueError):
                api.RepoInput(url=url)
        with self.assertRaises(ValueError):
            api.Analyze(repository_id=1,body=" ",issue_number=None)
        with self.assertRaises(ValueError):
            api.Analyze(repository_id=1,body="test",issue_number=1)

    def test_github_errors(self):
        with patch("backend.api.requests.get",side_effect=requests.Timeout("offline")):
            with self.assertRaises(api.HTTPException) as err:
                api.public_name("https://github.com/org/repo")
        self.assertEqual(err.exception.status_code,502)
        with patch("backend.api.requests.get",return_value=Mock(status_code=404)):
            with self.assertRaises(api.HTTPException) as err:
                api.public_name("https://github.com/org/repo")
        self.assertEqual(err.exception.status_code,422)

    def test_ollama_error(self):
        session = Mock()
        session.post.side_effect = requests.ConnectionError("offline")
        with self.assertRaisesRegex(RuntimeError,"Ollama"):
            ask_ollama(model="test",base_url="http://localhost:11434",system_prompt="",user_prompt="test",
                       temperature=.1,num_ctx=1024,num_predict=32,timeout=2,session=session)

    def test_documents_and_truncated_tree(self):
        session = Mock()
        session.get.side_effect = [Mock(ok=True,status_code=200,json=lambda:{"tree":{"sha":"abc"}}),
                                   Mock(ok=True,status_code=200,json=lambda:{"truncated":True})]
        with self.assertRaisesRegex(RuntimeError,"дерево"):
            list(jobs.document_blobs(session,"https://api.github.com/repos/a/b","abc"))

    def test_dense_demo_without_sparse_index(self):
        import hybrid_search_docs_v2 as legacy
        from rerank_docs import search_with_rerank
        self.assertIs(legacy.HybridDocumentSearcher, HybridDocumentSearcher)
        client = QdrantClient(":memory:")
        self.addCleanup(client.close)
        client.create_collection("docs", vectors_config=models.VectorParams(size=2, distance=models.Distance.COSINE))
        client.upsert("docs", [models.PointStruct(id=1, vector=[1., 0.], payload={"text": "test"})])
        with (patch("qdrant_client.QdrantClient", return_value=client),
              patch("sentence_transformers.SentenceTransformer") as dense,
              patch("fastembed.SparseTextEmbedding") as bm25):
            dense.return_value.encode.return_value.tolist.return_value = [1., 0.]
            search = HybridDocumentSearcher(collection="docs", dense_only=True, load_reranker=False)
            self.assertEqual(search.retrieve("test", mode="dense")[0].id, 1)
            search.rerank = Mock(return_value=[{"text": "test"}])
            self.assertEqual(search_with_rerank("test", searcher=search)[0]["text"], "test")
            bm25.assert_not_called()
            with self.assertRaisesRegex(RuntimeError, "BM25"):
                HybridDocumentSearcher(collection="docs", load_reranker=False)

    def test_repo_scoped_search_and_direct_pr(self):
        client = QdrantClient(":memory:")
        self.addCleanup(client.close)
        names = db.collections(8,0)
        for n in names.values():
            client.create_collection(n,vectors_config=models.VectorParams(size=2,distance=models.Distance.COSINE),
                sparse_vectors_config={"bm25":models.SparseVectorParams(modifier=models.Modifier.IDF)})
        def put(collection, pid, owner, **extra):
            client.upsert(names[collection],[models.PointStruct(id=pid,vector=[1.,0.],
                payload=dict(text="issue text",repository_key=owner,**extra))])
        put("docs",1,"alpha/a")
        put("docs",2,"beta/b")
        put("resolved",3,"alpha/a",url="issue",linked_pr="pr")
        put("solutions",solution_id("issue","pr"),"beta/b")
        with (patch("qdrant_client.QdrantClient",return_value=client),
              patch("sentence_transformers.SentenceTransformer"),patch("fastembed.SparseTextEmbedding")):
            search = HybridDocumentSearcher(with_issues=True,repository="alpha/a",collection=names["docs"],
                issue_collection=names["resolved"],solution_collection=names["solutions"],load_reranker=False)
        search.vectors = Mock(return_value=([1.,0.],None))
        points,_ = search.collect_candidates("test","dense",10)
        self.assertEqual({p.id for p in points},{1,3})

    def test_qdrant_failure_stops_embedding(self):
        from qdrant_client.http.exceptions import ResponseHandlingException
        client = Mock()
        client.get_collections.side_effect = ResponseHandlingException(ConnectionError("Qdrant offline"))
        with (patch.object(jobs,"public_session",return_value=(Mock(),"api",{})),
              patch("qdrant_client.QdrantClient",return_value=client),
              patch("sentence_transformers.SentenceTransformer") as model):
            with self.assertRaisesRegex(ResponseHandlingException,"Qdrant offline"):
                jobs.phase_index({"id":1},{"id":1,"name":"a/b"},0)
        model.assert_not_called()
        client.close.assert_called_once()


@unittest.skipUnless(os.getenv("ISSUEPILOT_TEST_ADMIN_DSN"),"set ISSUEPILOT_TEST_ADMIN_DSN for PostgreSQL integration")
class PostgresTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        admin = os.environ["ISSUEPILOT_TEST_ADMIN_DSN"]
        name = "issuepilot_test_"+uuid.uuid4().hex
        cls.admin = psycopg.connect(admin,autocommit=True)
        cls.admin.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(name)))
        cls.addClassCleanup(cls.admin.close)
        cls.addClassCleanup(cls.admin.execute,sql.SQL("DROP DATABASE {}").format(sql.Identifier(name)))
        config = conninfo_to_dict(admin)
        config["dbname"] = name
        cls.env = patch.dict(os.environ,DATABASE_URL=make_conninfo(**config))
        cls.env.start()
        cls.addClassCleanup(cls.env.stop)
        cls.web=TestClient(api.app)
        cls.web.__enter__()
        cls.addClassCleanup(cls.web.__exit__,None,None,None)

    def setUp(self):
        self.enterContext(patch.object(api.health, "inspect", return_value=[]))
        with db.connect() as conn:
            conn.execute("TRUNCATE tasks,issues,repositories RESTART IDENTITY CASCADE")

    def add(self,name):
        with patch.object(api,"public_name",return_value=name):
            response=self.web.post("/api/repositories",json={"url":"https://github.com/"+name})
        self.assertEqual(response.status_code,201,response.text)
        return response.json()["id"]

    def test_health_blocks_enqueue_and_preserves_existing_task(self):
        rid = self.add("a/project")
        route = f"/api/repositories/{rid}/sync"
        offline = api.health.Check(name="Worker", ok=False, detail="Offline")
        with patch.object(api.health, "inspect", return_value=[offline]):
            self.assertFalse(self.web.get("/api/health").json()[0]["ok"])
            self.assertEqual(self.web.post(route).status_code, 503)
            self.assertEqual(self.web.get("/api/tasks").json(), [])
        task = self.web.post(route).json()
        with patch.object(api.health, "inspect", return_value=[offline]):
            self.assertEqual(self.web.post(route).json()["id"], task["id"])

    def test_api_queue_publish_filter_and_isolation(self):
        a,b=self.add("a/project"),self.add("b/project")
        with ThreadPoolExecutor(4) as pool:
            ids=list(pool.map(lambda _:self.web.post(f"/api/repositories/{a}/sync").json()["id"],range(4)))
        self.assertEqual(len(set(ids)),1)
        def index(conn,task,phase):
            if phase=="classify":
                conn.execute("INSERT INTO issues(repository_id,slot,number,title,body,url,state,label,confidence,updated_at) "
                             "VALUES(%s,0,42,'Parser crash','empty','https://github.com/a/project/issues/42','open','bug',.9,now())",(a,))
            return {"slot":0,"docs_count":1}
        with db.connect(autocommit=True) as conn:
            worker.process_next(conn,index)
        self.assertEqual(self.web.get(f"/api/repositories/{a}").json()["issues_count"],1)
        self.assertEqual(self.web.get(f"/api/repositories/{a}/issues?q=crash&label=bug&state=open").json()["total"],1)
        self.assertEqual(self.web.get(f"/api/repositories/{a}/issues?page=2&page_size=1").json()["items"],[])
        self.assertEqual(self.web.get(f"/api/repositories/{b}/issues").json()["total"],0)
        self.assertEqual(self.web.post("/api/analyze",json={"repository_id":b,"issue_number":42}).status_code,404)
        queued=self.web.post("/api/analyze",json={"repository_id":a,"issue_number":42}).json()
        self.assertEqual(self.web.post("/api/tasks/"+queued["id"]+"/cancel").json()["status"],"cancelled")
        failed=self.web.post(f"/api/repositories/{a}/sync").json()
        with db.connect(autocommit=True) as conn:
            worker.process_next(conn,Mock(side_effect=RuntimeError("Qdrant offline")))
        result=self.web.get("/api/tasks/"+failed["id"]).json()
        self.assertEqual((result["status"],result["error"]),("failed","Qdrant offline"))
        self.assertEqual(self.web.get(f"/api/repositories/{a}").json()["issues_count"],1)

    def test_recover_and_gpu_lock(self):
        rid=self.add("a/repo")
        task=self.web.post(f"/api/repositories/{rid}/sync").json()
        with db.connect(autocommit=True) as first, db.connect(autocommit=True) as second:
            first.execute("SELECT pg_advisory_lock(%s)",(worker.LOCK,))
            self.assertTrue(api.health.database()[1].ok)
            self.assertFalse(second.execute("SELECT pg_try_advisory_lock(%s) AS ok",(worker.LOCK,)).fetchone()["ok"])
            first.execute("UPDATE tasks SET status='running' WHERE id=%s",(task["id"],))
            worker.recover(first)
            self.assertEqual(self.web.get("/api/tasks/"+task["id"]).json()["status"],"queued")

    def test_cancel_reaps_model_process_tree(self):
        rid=self.add("org/cancel")
        task=self.web.post(f"/api/repositories/{rid}/sync").json()
        with tempfile.TemporaryDirectory() as tmp:
            marker=Path(tmp)/"child.txt"
            child_code=("import os,time,torch; from pathlib import Path; "
                        "x=torch.zeros(1024,device='cuda' if torch.cuda.is_available() else 'cpu'); "
                        f"Path({str(marker)!r}).write_text(str(os.getpid())); time.sleep(120)")
            code=f"import sys,subprocess; sys.stdin.readline(); subprocess.run([sys.executable,'-c',{child_code!r}])"
            popen=subprocess.Popen
            def dummy(command,**kwargs):
                return popen([sys.executable,"-c",code],**kwargs)
            def run():
                with db.connect(autocommit=True) as conn:
                    worker.process_next(conn)
            with patch.object(worker.subprocess,"Popen",side_effect=dummy):
                thread=threading.Thread(target=run)
                thread.start()
                try:
                    until=time.monotonic()+50
                    while not marker.exists() and thread.is_alive() and time.monotonic()<until:
                        time.sleep(.2)
                    self.assertTrue(marker.exists(),self.web.get("/api/tasks/"+task["id"]).text)
                    child=psutil.Process(int(marker.read_text()))
                finally:
                    self.web.post("/api/tasks/"+task["id"]+"/cancel")
                    thread.join(15)
            self.assertFalse(thread.is_alive())
            child.wait(timeout=8)
            self.assertFalse(child.is_running())
            self.assertEqual(self.web.get("/api/tasks/"+task["id"]).json()["status"],"cancelled")
