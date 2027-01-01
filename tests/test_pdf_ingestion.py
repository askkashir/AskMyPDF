"""Exercise the real PDF reader and local search without credentials."""

import io
import os
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

from book_rag import EfficientRAGSystem, main
from library import LocalSearch, Passage, read_library


def write_pdf(path: Path, *pages: str, password: str | None = None) -> None:
    """Write a tiny fixture without committing a binary or requiring a PDF editor."""
    writer = PdfWriter()
    for text in pages:
        page = writer.add_blank_page(width=612, height=792)
        if not text:
            continue
        font = DictionaryObject(
            {
                NameObject("/Type"): NameObject("/Font"),
                NameObject("/Subtype"): NameObject("/Type1"),
                NameObject("/BaseFont"): NameObject("/Helvetica"),
            }
        )
        page["/Resources"][NameObject("/Font")] = DictionaryObject(
            {NameObject("/F1"): font}
        )
        stream = DecodedStreamObject()
        content = text.encode("ascii").hex()
        stream.set_data(f"BT /F1 8 Tf 20 740 Td <{content}> Tj ET".encode("ascii"))
        page[NameObject("/Contents")] = stream
    if password:
        writer.encrypt(password)
    writer.write(path)


class LibraryTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    def test_short_text_page_numbers_and_more_than_one_file(self):
        write_pdf(self.root / "b.PDF", "", "Room 42")
        write_pdf(self.root / "a.pdf", "Fee: 15")
        (self.root / "ignored.txt").write_text("not a PDF")
        self.assertEqual(
            read_library(self.root),
            [Passage("a.pdf", 1, "Fee: 15"), Passage("b.PDF", 2, "Room 42")],
        )

    def test_broken_locked_and_blank_files_do_not_hide_valid_pdf(self):
        (self.root / "corrupt.pdf").write_bytes(b"not a valid PDF")
        write_pdf(self.root / "locked.pdf", "Secret", password="locked")
        write_pdf(self.root / "scan.pdf", "")
        write_pdf(self.root / "notes.pdf", "Public")
        warnings = io.StringIO()
        with redirect_stderr(warnings):
            self.assertEqual(
                read_library(self.root), [Passage("notes.pdf", 1, "Public")]
            )
        for expected in ("corrupt.pdf", "password required", "OCR"):
            self.assertIn(expected, warnings.getvalue())

    def test_empty_directory_and_no_readable_text(self):
        with self.assertRaisesRegex(ValueError, "No PDFs"):
            read_library(self.root / "new")
        write_pdf(self.root / "empty.pdf", "")
        with (
            redirect_stderr(io.StringIO()),
            self.assertRaisesRegex(ValueError, "No readable"),
        ):
            read_library(self.root)

    def test_search_snippet_tracks_the_hit_and_escapes_fts_syntax(self):
        text = "Before " * 100 + "café موعد" + " after" * 100
        page = Passage("one.pdf", 1, text)
        search = LocalSearch([page])
        self.addCleanup(search.close)
        for query in ('"CAFE":***', "موعد", "OR - موعد"):
            (hit,) = search.search(query, 1)
            self.assertIn("café موعد", hit.text)
            self.assertLess(len(hit.text), len(text))
        self.assertFalse(search.search("...", 3))

    def test_reload_drops_deleted_and_replaced_pages(self):
        write_pdf(self.root / "one.pdf", "Alpha")
        write_pdf(self.root / "two.pdf", "Alpha")
        app = EfficientRAGSystem(str(self.root), offline=True, limit=1)
        self.addCleanup(app.close)
        self.assertEqual(app.ask_question("Alpha"), "[1] one.pdf · p. 1\nAlpha")
        (self.root / "one.pdf").unlink()
        write_pdf(self.root / "two.pdf", "Beta")
        app.reingest()
        self.assertEqual(app.files, ["two.pdf"])
        self.assertEqual(app.last_sources, [])
        self.assertIn("No matching", app.ask_question("Alpha"))
        self.assertIn("Beta", app.ask_question("Beta"))

    def test_search_stays_offline_with_key(self):
        write_pdf(self.root / "courses.pdf", "", "Lab in Room 42")
        proc = subprocess.run(
            [
                sys.executable,
                "-c",
                (
                    "import sys,book_rag; book_rag.main(['--search','42','--docs',sys.argv[1]]); "
                    "assert 'gemini_backend' not in sys.modules"
                ),
                str(self.root),
            ],
            env={**os.environ, "GOOGLE_API_KEY": "unused"},
            text=True,
            capture_output=True,
            check=True,
        )
        self.assertIn("[1] courses.pdf · p. 2", proc.stdout)

    def test_multiple_files_require_explicit_consent_for_gemini(self):
        write_pdf(self.root / "one.pdf", "Alpha")
        write_pdf(self.root / "two.pdf", "Beta")
        with (
            patch.dict(os.environ, GOOGLE_API_KEY="unused"),
            patch("book_rag.load_dotenv"),
        ):
            app = EfficientRAGSystem(str(self.root))
            self.addCleanup(app.close)
            self.assertIn("Local search", app.status())
            (self.root / "one.pdf").unlink()
            app.reingest()
            self.assertIn("Local search", app.status())

    def test_cli_validates_input_and_handles_missing_key(self):
        with (
            redirect_stderr(io.StringIO()) as err,
            patch.dict(os.environ, clear=True),
            patch("book_rag.load_dotenv"),
        ):
            self.assertEqual(main(["--ask", "Where?"]), 1)
            self.assertIn("GOOGLE_API_KEY", err.getvalue())
            for args in (
                ["--limit", "0"],
                ["--search", " "],
                ["--offline", "--gemini"],
            ):
                with self.assertRaises(SystemExit) as caught:
                    main(args)
                self.assertEqual(caught.exception.code, 2)

    def test_interactive_source_commands(self):
        write_pdf(self.root / "notes.pdf", "DNA")
        with (
            patch(
                "builtins.input",
                side_effect=["DNA", "sources", "clear", "sources", "quit"],
            ),
            redirect_stdout(io.StringIO()) as out,
        ):
            self.assertEqual(main(["--offline", "--docs", str(self.root)]), 0)
        self.assertEqual(out.getvalue().count("[1] notes.pdf · p. 1"), 2)
        self.assertIn("No sources yet", out.getvalue())


if __name__ == "__main__":
    unittest.main()
