"""Read text pages from a local PDF folder and search them without a network."""

import re
import sqlite3
import sys
from dataclasses import dataclass
from pathlib import Path

from pypdf import PdfReader


@dataclass(frozen=True)
class Passage:
    filename: str
    page: int  # Physical PDF page, starting at 1.
    text: str

    @property
    def label(self) -> str:
        return f"{self.filename} · p. {self.page}"


def read_library(folder: Path) -> list[Passage]:
    """Read files in a stable order. One bad file shouldn't hide its neighbors."""
    folder.mkdir(exist_ok=True, parents=True)
    files = sorted(
        (p for p in folder.iterdir() if p.is_file() and p.suffix.lower() == ".pdf"),
        key=lambda p: (p.name.casefold(), p.name),
    )
    if not files:
        raise ValueError(f"No PDFs found. Add a PDF to {folder} and try again.")

    pages = []
    for path in files:
        before = len(pages)
        try:
            with path.open("rb") as stream:
                reader = PdfReader(stream)
                if reader.is_encrypted and not reader.decrypt(""):
                    print(f"Skipped {path.name} (password required).", file=sys.stderr)
                    continue
                for number, page in enumerate(reader.pages, 1):
                    try:
                        text = page.extract_text() or ""
                    except Exception as exc:  # noqa: BLE001 - isolate PDF parser failures
                        print(
                            f"Skipped {path.name} p. {number} ({type(exc).__name__}).",
                            file=sys.stderr,
                        )
                        continue
                    # Keep short answers, numbers, and non-Latin scripts.
                    text = " ".join(text.replace("\x00", " ").split())
                    if text:
                        pages.append(Passage(path.name, number, text))
        except Exception as exc:  # noqa: BLE001 - isolate PDF parser failures
            print(
                f"Could not read {path.name} ({type(exc).__name__}).", file=sys.stderr
            )
            continue
        if len(pages) == before:
            print(f"No text in {path.name}. Scans may need OCR.", file=sys.stderr)
    if not pages:
        raise ValueError("No readable text. Try an unlocked PDF with selectable text.")
    return pages


class LocalSearch:
    """Rank pages with SQLite FTS5 and return excerpts centered on query terms."""

    def __init__(self, pages: list[Passage]):
        self.db = sqlite3.connect(":memory:")
        try:
            self.db.execute(
                "CREATE VIRTUAL TABLE pages USING fts5(text, filename UNINDEXED, page UNINDEXED)"
            )
        except sqlite3.OperationalError as exc:
            self.db.close()
            raise RuntimeError(
                "Local search requires SQLite with FTS5 enabled."
            ) from exc
        self.db.executemany(
            "INSERT INTO pages VALUES (?, ?, ?)",
            ((p.text, p.filename, p.page) for p in pages),
        )

    def search(self, question: str, limit: int) -> list[Passage]:
        # Bind a literal-term query, so a question containing quotes, minus
        # signs or the word OR cannot become an FTS operator or syntax error.
        terms = list(dict.fromkeys(re.findall(r"[^\W_]+", question.lower())))
        if not terms:
            return []
        match = " OR ".join(f'"{term}"' for term in terms[:32])
        rows = self.db.execute(
            """SELECT filename, page, snippet(pages, 0, '', '', ' … ', 48)
               FROM pages WHERE pages MATCH ? ORDER BY rank, rowid LIMIT ?""",
            (match, limit),
        )
        return [Passage(*row) for row in rows]

    def close(self) -> None:
        self.db.close()
