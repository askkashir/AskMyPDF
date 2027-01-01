# LangChain RAG System

A Retrieval-Augmented Generation (RAG) system built with LangChain that allows you to chat with PDF documents using Google's Gemini AI model.

## Features

- **PDF Document Processing**: Automatically loads and processes PDF files from the `docs/` directory
- **Vector Database**: Uses ChromaDB for efficient document storage and retrieval
- **Smart Retrieval**: Implements similarity-based document retrieval with configurable thresholds
- **Chat Interface**: Interactive command-line chat interface with conversation history
- **Google Gemini Integration**: Powered by Google's Gemini AI model for high-quality responses
- **Efficient Text Processing**: Advanced text cleaning and chunking strategies

## Prerequisites

- Python 3.10–3.12
- Google API Key for Gemini AI

## Installation

1. Clone this repository:
```bash
git clone https://github.com/askkashir/AskMyPDF.git
cd AskMyPDF
```

2. Create a virtual environment:
```bash
python -m venv venv
```

3. Activate the virtual environment:
   - On Windows:
   ```bash
   venv\Scripts\activate
   ```
   - On macOS/Linux:
   ```bash
   source venv/bin/activate
   ```

4. Install required dependencies:
```bash
python -m pip install -r requirements.txt
```

5. Set up environment variables:
   - Create a `.env` file in the project root
   - Add your Google API key:
   ```
   GOOGLE_API_KEY=your_google_api_key_here
   ```

## Usage

1. Place your PDF documents in the `docs/` directory

2. Run the RAG system:
```bash
python book_rag.py
```

3. The system will automatically:
   - Process your PDF documents
   - Create a vector database
   - Start an interactive chat session

4. Chat commands:
   - Type your questions naturally
   - Use `quit` or `exit` to end the session
   - Use `clear` to clear chat history
   - Use `reingest` to reprocess documents

## Project Structure

```
LangChain/
├── book_rag.py          # Main RAG system implementation
├── docs/                # Directory for PDF documents
├── db/                  # ChromaDB vector database storage
├── venv/                # Virtual environment
├── .env                 # Environment variables (create this)
├── requirements.txt     # Python dependencies
├── .gitignore          # Git ignore rules
└── README.md           # This file
```

## Configuration

The system uses the following default configurations:
- **Chunk Size**: 800 characters
- **Chunk Overlap**: 150 characters
- **Retrieval Count**: 3 documents
- **Similarity Threshold**: 0.3
- **LLM Temperature**: 0.2

These can be modified in the `EfficientRAGSystem` class in `book_rag.py`.

## How It Works

1. **Document Processing**: PDFs are loaded and split into manageable chunks
2. **Embedding Generation**: Text chunks are converted to embeddings using Google's embedding model
3. **Vector Storage**: Embeddings are stored in ChromaDB for fast retrieval
4. **Query Processing**: User questions are embedded and matched against stored documents
5. **Context Assembly**: Relevant document chunks are retrieved and formatted
6. **Response Generation**: Gemini AI generates responses based on retrieved context

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

## License

This project is open source and available under the [MIT License](LICENSE).

## Troubleshooting

- **API Key Issues**: Ensure your Google API key is valid and has access to Gemini AI
- **PDF Processing**: Make sure your PDF files are text-based (not scanned images)
- **Memory Issues**: For large documents, consider reducing chunk size or increasing overlap
- **Database Issues**: Delete the `db/` directory to reset the vector database

## Support

If you encounter any issues or have questions, please open an issue on GitHub.