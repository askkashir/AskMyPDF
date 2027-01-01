"""Search PDFs on this computer or ask Gemini for answers with page references."""

import argparse
import os
import re
import sys
from contextlib import contextmanager
from pathlib import Path

from dotenv import load_dotenv

from library import LocalSearch, Passage, read_library


@contextmanager
def gemini_request():
    """Keep provider payloads, keys and document text out of CLI errors."""
    try:
        yield
    except Exception as exc:  # noqa: BLE001 - redact third-party error payloads
        raise RuntimeError(
            f"Gemini request failed ({type(exc).__name__}). "
            "Check your key, model and connection, or use --offline."
        ) from None


def format_matches(passages: list[Passage]) -> str:
    """Show the source and the matching words together, including in offline mode."""
    return "\n\n".join(f"[{i}] {p.label}\n{p.text}" for i, p in enumerate(passages, 1))


class EfficientRAGSystem:
    """Search the current PDF library and manage a short conversation."""

    def __init__(
        self,
        docs_folder: str = "docs",
        db_path: str = "db/askmypdf",
        *,
        offline: bool | None = None,
        limit: int = 3,
    ):
        self.folder = Path(docs_folder)
        self.db_path = Path(db_path)
        self.limit = limit
        self.chat_history: list[tuple[str, str]] = []
        self.local: LocalSearch | None = None
        self.gemini = None
        self.files: list[str] = []
        self.last_sources: list[Passage] = []
        if offline is not True:
            load_dotenv()
        key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
        if offline is False and not key:
            raise ValueError("Set GOOGLE_API_KEY in .env or use --offline.")
        self._key = key if not offline else None
        self._explicit_chat = offline is False
        self.reingest()

    def reingest(self) -> None:
        """Refresh the file list and discard conversation context from older PDFs."""
        pages = read_library(self.folder)
        files = sorted({p.filename for p in pages}, key=str.casefold)
        # Older versions only sent one PDF to Gemini. Bringing more documents
        # into scope requires an explicit opt-in, even if a key is configured.
        single_pdf = len(files) == 1 and (not self.files or self.files == files)
        use_gemini = self._key and (
            self._explicit_chat or (self.local is None and single_pdf)
        )
        if use_gemini:
            try:
                from gemini_backend import GeminiSearch
            except ImportError as exc:
                raise RuntimeError(
                    "Install requirements.txt for Gemini chat or use --offline."
                ) from exc
            print("Gemini mode sends PDF text to Google for indexing.", file=sys.stderr)
            with gemini_request():
                backend = self.gemini or GeminiSearch(
                    self.folder, self.db_path, self._key
                )
                backend.refresh(pages)
            self.gemini = backend
        else:
            self.gemini = None
        if self.local:
            self.local.close()
        self.local = None if self.gemini else LocalSearch(pages)
        self.files = files
        self.clear()

    def clear(self) -> None:
        self.chat_history.clear()
        self.last_sources.clear()

    def close(self) -> None:
        if self.local:
            self.local.close()

    def ask_question(self, question: str) -> str:
        """Answer using numbered excerpts or show matching pages directly."""
        question = question.strip()
        self.last_sources = []
        if not question:
            return "Enter a question or search term."
        if self.local:
            self.last_sources = self.local.search(question, self.limit)
            return format_matches(self.last_sources) or "No matching pages found."

        if question.casefold() in {"hi", "hey", "hello", "thanks", "thank you"}:
            return "What would you like to know about your PDFs?"
        with gemini_request():
            passages = self.gemini.search(question, self.limit)
        if not passages:
            return "I couldn't find enough information in these PDFs."
        self.last_sources = passages
        with gemini_request():
            answer = self.gemini.answer(question, passages, self.chat_history)
        if not answer or answer == "NO_ANSWER":
            return "I couldn't find enough information in these PDFs."
        # If the model omits or invents reference numbers, show direct evidence.
        tags = set(re.findall(r"\[S([^\]]*)\]", answer))
        if not tags or not tags <= {str(n) for n in range(1, len(passages) + 1)}:
            return "Matching excerpts:\n\n" + format_matches(passages)
        cited = sorted(int(tag) for tag in tags)
        answer = re.sub(r"\[S(\d+)\]", r"[\1]", answer)
        self.chat_history.append((question, answer))
        self.chat_history = self.chat_history[-2:]
        labels = "\n".join(f"[{n}] {passages[n - 1].label}" for n in cited)
        return f"{answer}\n\nSources\n{labels}"

    def status(self) -> str:
        mode = "Gemini chat" if self.gemini else "Local search"
        suffix = "" if len(self.files) == 1 else "s"
        return f"{mode} · {len(self.files)} PDF{suffix}\n" + "\n".join(
            f"  {name}" for name in self.files
        )

    def run_chat(self) -> None:
        print(self.status())
        if self._key and not self.gemini:
            print("Use --gemini to send text from multiple PDFs to Google.")
        print("Commands: files, sources, clear, reingest, quit")
        while True:
            try:
                text = input("\nAskMyPDF > ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                return
            command = text.casefold()
            if not command:
                continue
            if command in {"exit", "quit"}:
                return
            if command == "files":
                print(self.status())
            elif command == "sources":
                print(format_matches(self.last_sources) or "No sources yet.")
            elif command == "clear":
                self.clear()
                print("Conversation cleared.")
            elif command == "reingest":
                self.reingest()
                print(self.status())
            else:
                try:
                    print(self.ask_question(text))
                except RuntimeError as exc:
                    print(exc, file=sys.stderr)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="With one readable PDF and a Google API key, the default is Gemini chat. "
        "Use --offline to keep all content on your computer.",
    )
    parser.add_argument("--docs", default="docs", help="PDF directory (default: docs)")
    parser.add_argument("--limit", type=int, default=3, help="Results per query (1–10)")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--offline", action="store_true", help="Interactive local search")
    mode.add_argument("--search", metavar="TEXT", help="Search locally once, then exit")
    mode.add_argument(
        "--gemini", action="store_true", help="Chat with all PDFs via Google"
    )
    mode.add_argument("--ask", metavar="QUESTION", help="Ask Gemini once, then exit")
    args = parser.parse_args(argv)
    if not 1 <= args.limit <= 10:
        parser.error("--limit must be between 1 and 10")
    query = args.search if args.search is not None else args.ask
    if query is not None and not query.strip():
        parser.error("Enter a nonempty search term or question.")
    offline = None
    if args.offline or args.search is not None:
        offline = True
    elif args.gemini or args.ask is not None:
        offline = False
    try:
        app = EfficientRAGSystem(args.docs, offline=offline, limit=args.limit)
        try:
            if query is not None:
                print(app.ask_question(query))
            else:
                app.run_chat()
        finally:
            app.close()
    except (ValueError, OSError, RuntimeError) as exc:
        print(f"AskMyPDF: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130
    return 0


if __name__ == "__main__":
    sys.exit(main())
