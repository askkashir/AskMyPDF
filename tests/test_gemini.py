"""Use real Chroma storage and stand-ins for the two network calls."""

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from test_pdf_ingestion import write_pdf

from book_rag import EfficientRAGSystem
from library import Passage

try:
    from langchain_core.messages import AIMessage

    import gemini_backend
except ModuleNotFoundError as exc:
    if exc.name not in {"chromadb", "langchain_core"}:
        raise
    raise unittest.SkipTest(
        "Install requirements.txt to test Gemini and Chroma"
    ) from exc


class FakeEmbeddings:
    def __init__(self):
        self.uploaded = []

    def embed_documents(self, texts):
        self.uploaded.extend(texts)
        return [self.embed_query(text) for text in texts]

    def embed_query(self, text):
        return [1.0, 0.0] if "DNA" in text else [0.0, 1.0]


class GeminiTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.db = self.folder / "db"
        self.embeddings = FakeEmbeddings()
        self.model = Mock()
        for mock in (
            patch.dict(
                os.environ, GOOGLE_API_KEY="unit-test", ANONYMIZED_TELEMETRY="False"
            ),
            patch("book_rag.load_dotenv"),
            patch.object(
                gemini_backend,
                "GoogleGenerativeAIEmbeddings",
                return_value=self.embeddings,
            ),
            patch.object(
                gemini_backend, "ChatGoogleGenerativeAI", return_value=self.model
            ),
        ):
            mock.start()
            self.addCleanup(mock.stop)

    def app(self):
        app = EfficientRAGSystem(str(self.folder), str(self.db), offline=False)
        self.addCleanup(app.close)
        return app

    def test_citations_use_actual_filenames_and_physical_pages(self):
        write_pdf(self.folder / "genetics.pdf", "", "DNA stores information.")
        write_pdf(self.folder / "other.pdf", "History")
        self.model.invoke.return_value = AIMessage(
            content="It stores information [S1]."
        )
        app = self.app()
        result = app.ask_question("DNA")
        self.assertIn("[1] genetics.pdf · p. 2", result)
        self.assertNotIn("other.pdf", result)
        prompt = json.loads(self.model.invoke.call_args.args[0][1][1])
        self.assertEqual(prompt["excerpts"], {"S1": "DNA stores information."})
        self.assertEqual(len(app.chat_history), 1)
        app.clear()
        self.assertFalse(app.last_sources)
        self.assertFalse(app.chat_history)

    def test_change_one_document_and_remove_another(self):
        self.db.mkdir()
        sentinel = self.db / "unrelated.txt"
        sentinel.write_text("keep this")
        write_pdf(self.folder / "one.pdf", "DNA")
        write_pdf(self.folder / "two.pdf", "History")
        app = self.app()
        self.assertCountEqual(self.embeddings.uploaded, ["DNA", "History"])
        self.embeddings.uploaded.clear()
        app = self.app()  # Reopen the persisted collection.
        self.assertEqual(self.embeddings.uploaded, [])
        write_pdf(self.folder / "one.pdf", "DNA revised")
        app.reingest()
        self.assertEqual(self.embeddings.uploaded, ["DNA revised"])
        (self.folder / "two.pdf").unlink()
        app.reingest()
        self.assertEqual(app.gemini.store.get()["documents"], ["DNA revised"])
        self.assertEqual(sentinel.read_text(), "keep this")

    def test_failed_refresh_does_not_delete_previous_index(self):
        write_pdf(self.folder / "one.pdf", "DNA")
        app = self.app()
        write_pdf(self.folder / "one.pdf", "Changed")
        with (
            patch.object(self.embeddings, "embed_documents", side_effect=TimeoutError),
            self.assertRaisesRegex(RuntimeError, "TimeoutError"),
        ):
            app.reingest()
        self.assertEqual(app.gemini.store.get()["documents"], ["DNA"])
        app.reingest()
        self.assertEqual(app.gemini.store.get()["documents"], ["Changed"])

    def test_do_not_invent_citations_or_answer_without_matches(self):
        write_pdf(self.folder / "one.pdf", "DNA sequence")
        app = self.app()
        self.assertIn("enough information", app.ask_question("History"))
        self.model.invoke.assert_not_called()
        for invalid in ("No citation", "Array[1]", "Incorrect [S0]", "Wrong [S1] [S2]"):
            self.model.invoke.return_value = AIMessage(content=invalid)
            self.assertEqual(
                app.ask_question("DNA"),
                "Matching excerpts:\n\n[1] one.pdf · p. 1\nDNA sequence",
            )
        self.assertEqual(app.last_sources, [Passage("one.pdf", 1, "DNA sequence")])
        self.assertFalse(app.chat_history)

    def test_empty_response_and_provider_errors(self):
        write_pdf(self.folder / "notes.pdf", "DNA")
        app = self.app()
        self.model.invoke.return_value = AIMessage(content="")
        self.assertIn("enough information", app.ask_question("DNA"))
        self.model.invoke.side_effect = ValueError("private contents")
        with self.assertRaises(RuntimeError) as error:
            app.ask_question("DNA")
        self.assertNotIn("private contents", str(error.exception))
        self.assertFalse(app.chat_history)
