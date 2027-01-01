# AskMyPDF

[![Tests](https://github.com/askkashir/AskMyPDF/actions/workflows/tests.yml/badge.svg)](https://github.com/askkashir/AskMyPDF/actions/workflows/tests.yml)

Find a passage across a folder of PDFs, then go straight to the page it came from. Search runs on your computer with no API key. For a written answer with numbered references, you can also use Gemini.

## Search locally

Use Python 3.10–3.12 with SQLite FTS5. From a terminal, run the following commands.

```sh
git clone https://github.com/askkashir/AskMyPDF.git
cd AskMyPDF
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-local.txt
```

On Windows PowerShell, activate the environment with `.venv\Scripts\Activate.ps1`.

Put your PDFs in `docs/`, or point `--docs` at a folder that already contains them. AskMyPDF reads the PDF files directly inside the folder.

```sh
python book_rag.py --docs ./notes --search "office hours" --limit 2
```

For example, a search across two course handouts might return these excerpts.

```text
[1] syllabus.pdf · p. 2
Office hours run from 2 to 4 on Thursdays in Room 42.

[2] project-guide.pdf · p. 7
Bring your proposal to office hours before submitting it.
```

Page numbers start at 1 and count physical PDF pages, including covers and blank pages. They can differ from a number printed in the footer.

Use `python book_rag.py --offline` for an interactive search session. SQLite ranks pages by the words they share with your query and shows the text around each match. Both `--search` and `--offline` keep PDF text in memory and make no Gemini calls, even with a key configured.

## Ask Gemini

Install the full dependencies and add a [Google API key](https://aistudio.google.com/apikey) to a local `.env` file as `GOOGLE_API_KEY=your_key_here`. See [`.env.example`](.env.example) for the optional model setting.

```sh
python -m pip install -r requirements.txt
python book_rag.py --docs ./notes --ask "When should I bring my proposal?"
python book_rag.py --docs ./notes --gemini
```

**What leaves your computer** — Gemini mode sends extracted text for embeddings, then sends your question, relevant excerpts and up to two previous exchanges to Google. API charges may apply. Choose a folder containing only documents you want to share.

Running `python book_rag.py` without a mode keeps the original single-PDF chat behavior when a key is configured. With multiple readable PDFs or no key, it starts local search. Use `--gemini` or `--ask` to enable Gemini for the whole folder.

Answers link numbered references to filenames and pages from the local index. If Gemini returns missing or invalid reference numbers, AskMyPDF shows the retrieved passages instead. Check the quoted evidence before relying on an answer.

## Interactive commands

| Command | What it does |
| --- | --- |
| `files` | Show the current mode and list the PDFs with readable text. |
| `sources` | Read the passages retrieved for your last query. |
| `clear` | Clear the conversation and last results. |
| `reingest` | Refresh the folder after adding, changing or removing PDFs. |
| `quit` or `exit` | Leave the session. |

Use `--limit` to choose 1–10 results per query. The default is 3.

## Index and file handling

- Local mode rebuilds its in-memory search index when you start or run `reingest`.
- Gemini mode stores text and vectors under `db/askmypdf/`. Unchanged chunks reuse their embeddings. Old entries are removed from the active collection after new chunks are indexed successfully. The older `db/chroma_db/` directory is left alone.
- Both modes skip locked or unreadable files with a warning. For scans, run OCR first to add selectable text.
- `docs/`, `db/`, and `.env` are ignored by Git. Treat the local database as private because it contains document text.

## Development

Run `python -m unittest discover -s tests -v` from the project root. The full suite exercises real PDFs and local Chroma storage with simulated Google responses. No API key is needed. The local-only installation skips the Gemini integration tests.

[Contribution guide](CONTRIBUTING.md) · [MIT license](LICENSE)
