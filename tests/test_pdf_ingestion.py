"""Exercise PDF ingestion without a Gemini API key or a vector database."""

import tempfile
import unittest
from pathlib import Path

from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

from book_rag import EfficientRAGSystem


class PDFIngestionTests(unittest.TestCase):
    def test_load_text_and_skip_blank_page(self):
        text = (
            "The first page of this document is intentionally blank. "
            "Only this paragraph should be indexed for use in the chat."
        )
        writer = PdfWriter()
        writer.add_blank_page(width=612, height=792)
        page = writer.add_blank_page(width=612, height=792)
        font = DictionaryObject(
            {
                NameObject("/Type"): NameObject("/Font"),
                NameObject("/Subtype"): NameObject("/Type1"),
                NameObject("/BaseFont"): NameObject("/Helvetica"),
            }
        )
        page["/Resources"][NameObject("/Font")] = DictionaryObject(
            {
                NameObject("/F1"): font,
            }
        )
        stream = DecodedStreamObject()
        stream.set_data(f"BT /F1 8 Tf 20 740 Td ({text}) Tj ET".encode("ascii"))
        page[NameObject("/Contents")] = stream

        # Isolate the loader from the constructor's API and database setup.
        system = EfficientRAGSystem.__new__(EfficientRAGSystem)
        system.book_title = "Example"
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "example.pdf"
            writer.write(path)
            chunks = system._load_and_split_pdf(str(path))

        self.assertEqual([chunk.page_content for chunk in chunks], [text])
        self.assertEqual(chunks[0].metadata["page"], 1)
        self.assertEqual(chunks[0].metadata["source_file"], "Example")


if __name__ == "__main__":
    unittest.main()
