import io
import json
import unittest
from contextlib import redirect_stdout, redirect_stderr
from dataclasses import asdict
from unittest.mock import patch
import rag_pipeline as rag


class SequentialRAGTests(unittest.TestCase):
    def setUp(self):
        self.cfg = rag.RAGSettings(num_ctx=4096)
        self.src = rag.Source(
            marker="S1", title="Memory", section="Persistence",
            source="doc.mdx", source_url="https://example.com/doc", text="Use a checkpointer for persistence.",
            point_id="abc", language="python", product="langchain",
            retrieval_score=0.5, rerank_score=0.95, preference_bonus=0.0,
        )
        self.retrieved = rag.RAGResult(question="How?", answer="", model="glm-4.7-flash",
                                       citations=[], sources=[self.src])

    def test_child_serialization(self):
        payload = {"settings":asdict(self.cfg),"question":"How?","issue_title":"","issue_body":"","issue_url":""}
        class Searcher:
            def __init__(self, cfg, *, in_process):
                self.cfg=cfg
                self_outer.assertTrue(in_process)
                print("Models loaded on cuda:0")
            def answer(self, *args, **kwargs):
                self.tested = True
                return rag.RAGResult(question="How?", answer="", model="glm-4.7-flash",citations=[],sources=[self_outer.src])
        self_outer=self
        with patch.object(rag, "RAGPipeline", Searcher), patch.object(rag.sys, "stdin", io.StringIO(json.dumps(payload))):
            stdout=io.StringIO()
            with redirect_stdout(stdout):
                rag._retrieve_worker()
        data=json.loads(stdout.getvalue())
        self.assertEqual(data["sources"][0]["marker"],"S1")
        self.assertNotIn("Models loaded",stdout.getvalue())

    def test_subprocess_is_called_and_result_parsed(self):
        import subprocess
        completed=subprocess.CompletedProcess(["python"],0,stdout=json.dumps(self.retrieved.to_dict()),stderr="")
        with patch.object(rag.subprocess, "run", return_value=completed) as p:
            output=rag.retrieve_in_subprocess(self.cfg,question="How?")
        self.assertEqual(output.sources[0].text,self.src.text)
        self.assertIn("--_retrieve_worker",p.call_args.args[0])
        self.assertEqual(json.loads(p.call_args.kwargs["input"])["settings"]["num_ctx"],4096)

    def test_ask_generated_only_after_retrieval(self):
        events=[]
        def fake_retrieve(*a,**k):
            events.append("child exited")
            return self.retrieved
        def fake_finish(**kwargs):
            events.append("Ollama")
            self.assertEqual(kwargs["selected"][0].text,self.src.text)
            return rag.RAGResult(question="How?",answer="Use checkpointer [S1].",model="glm",citations=[self.src.citation()],sources=[self.src])
        with patch.object(rag, "retrieve_in_subprocess",side_effect=fake_retrieve),patch.object(rag,"finish_answer",side_effect=fake_finish):
            stdout=io.StringIO()
            with redirect_stdout(stdout), redirect_stderr(io.StringIO()):
                result=rag.main(["How?","--num-ctx","4096","--json"])
        self.assertEqual(events,["child exited","Ollama"])
        self.assertIn('"answer": "Use checkpointer [S1]."', stdout.getvalue())

    def test_finish_answer_uses_only_grounded_context(self):
        def fake_generator(**kwargs):
            self.assertIn("[S1]",kwargs["user_prompt"])
            self.assertIn("checkpointer",kwargs["user_prompt"])
            return "Try a checkpointer [S1]."
        r=rag.finish_answer(cfg=self.cfg,query="How?",question="How?",selected=[self.src],generator=fake_generator)
        self.assertEqual(len(r.citations),1)

    def test_repository_manual_can_supply_two_relevant_sections(self):
        rows = [dict(id=str(i), source="manual" if i < 3 else str(i),
                     text=f"Section {i} covers a different part of a multipart request.")
                for i in range(12)]
        cfg = rag.RAGSettings(repository="owner/project", top_k=10, max_per_document=3)
        sources = rag.select_sources(rows, cfg)
        self.assertEqual([s.point_id for s in sources[:3]], ["0", "1", "3"])
        self.assertEqual(len(sources), 10)

    def test_russian_request_after_english_sources(self):
        def generate(**kwargs):
            prompt = kwargs["user_prompt"]
            self.assertGreater(prompt.index("Ответь на русском"), prompt.index("END [S1]"))
            return "Проверьте конфигурацию [S1]."
        rag.finish_answer(cfg=self.cfg, query="Как настроить?", question="Как настроить?",
                          selected=[self.src], generator=generate)

    def test_error_propagation(self):
        import subprocess
        completed=subprocess.CompletedProcess(["python"],1,stdout="",stderr="no qdrant")
        with patch.object(rag.subprocess, "run", return_value=completed):
            with self.assertRaisesRegex(RuntimeError,"no qdrant"):
                rag.retrieve_in_subprocess(self.cfg,question="How?")

    def test_public_pipeline_uses_sequential_retrieval(self):
        import rag_pipeline_sequential as legacy
        self.assertIs(legacy, rag)
        pipeline = legacy.RAGPipeline(legacy.RAGSettings(), generator=lambda **kw: "Use persistence [S1].")
        with patch.object(rag, "retrieve_in_subprocess", return_value=self.retrieved) as child:
            answer = pipeline.answer("How?", language="python")
        self.assertEqual(child.call_args.args[0].language, "python")
        self.assertEqual(answer.citations[0]["marker"], "S1")

if __name__ == '__main__':
    unittest.main()
