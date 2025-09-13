#!/usr/bin/env python3
"""
Efficient RAG System for PDF Question-Answering (Optimized)
===========================================================

An optimized single-file RAG system with smart retrieval and better chunking.

Usage:
    python book_rag.py

Requirements:
    - Place your PDF file in the 'docs/' folder  
    - Set GOOGLE_API_KEY in your .env file
    - pip install langchain langchain-google-genai langchain-chroma langchain-community pypdf python-dotenv
"""

import os
import sys
import re
from pathlib import Path
from typing import List, Optional, Dict, Any
import shutil

# LangChain imports
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_chroma import Chroma
from langchain.schema import Document, HumanMessage

# Environment management
from dotenv import load_dotenv

class EfficientRAGSystem:
    """An optimized RAG system with smart retrieval and better processing."""
    
    def __init__(self, docs_folder: str = "docs", db_path: str = "db/chroma_db"):
        self.docs_folder = docs_folder
        self.db_path = db_path
        self.vectordb = None
        self.retriever = None
        self.llm = None
        self.chat_history = []
        self.book_title = "the book"  # Will be extracted from PDF
        
        # Setup environment
        self._setup_environment()
        
        # Check if we need to ingest or can load existing DB
        if self._database_exists():
            print("📚 Found existing database, loading...")
            self._load_existing_database()
        else:
            print("📥 No database found, starting optimized ingestion...")
            self._ingest_documents()
        
        # Setup chat components
        self._setup_chat_components()
    
    def _setup_environment(self) -> None:
        """Load environment variables and validate API keys."""
        load_dotenv()
        
        if not os.getenv("GOOGLE_API_KEY"):
            print("❌ Error: GOOGLE_API_KEY not found in environment variables.")
            print("Please create a .env file with: GOOGLE_API_KEY=your_google_api_key_here")
            sys.exit(1)
        
        print("✅ Environment setup complete")
    
    def _database_exists(self) -> bool:
        """Check if the vector database already exists."""
        return Path(self.db_path).exists()
    
    def _find_pdf_file(self) -> Optional[str]:
        """Find the first PDF file in the docs folder."""
        docs_path = Path(self.docs_folder)
        
        if not docs_path.exists():
            docs_path.mkdir(parents=True, exist_ok=True)
            print(f"❌ No PDF files found. Please place your PDF file in the '{self.docs_folder}' folder.")
            return None
        
        pdf_files = list(docs_path.glob("*.pdf"))
        
        if not pdf_files:
            print(f"❌ No PDF files found in '{self.docs_folder}' folder.")
            return None
        
        pdf_file = str(pdf_files[0])
        # Extract book title from filename
        self.book_title = pdf_files[0].stem.replace("-", " ").replace("_", " ").title()
        print(f"📄 Found PDF: {pdf_file}")
        print(f"📚 Book title detected: {self.book_title}")
        
        return pdf_file
    
    def _clean_text(self, text: str) -> str:
        """Clean and filter text content."""
        # Remove excessive whitespace
        text = re.sub(r'\s+', ' ', text).strip()
        
        # Skip chunks that are mostly junk
        if len(text) < 50:  # Too short
            return ""
        
        # Skip chunks that are mostly numbers/symbols
        if len(re.sub(r'[^a-zA-Z\s]', '', text)) < len(text) * 0.3:
            return ""
        
        # Skip chunks that are mostly blank lines or underscores
        if text.count('_') > len(text) * 0.3:
            return ""
        
        return text
    
    def _load_and_split_pdf(self, pdf_path: str) -> List[Document]:
        """Load PDF and split into high-quality chunks."""
        print(f"📖 Loading PDF: {pdf_path}")
        
        try:
            # Load PDF
            loader = PyPDFLoader(pdf_path)
            documents = loader.load()
            print(f"✅ Loaded {len(documents)} pages from PDF")
            
            # Clean documents first
            cleaned_docs = []
            for doc in documents:
                cleaned_text = self._clean_text(doc.page_content)
                if cleaned_text:  # Only keep non-empty, quality text
                    doc.page_content = cleaned_text
                    cleaned_docs.append(doc)
            
            print(f"✅ Cleaned to {len(cleaned_docs)} quality pages")
            
            # Use better chunking strategy
            text_splitter = RecursiveCharacterTextSplitter(
                chunk_size=800,    # Slightly smaller for better precision
                chunk_overlap=150,  # Good overlap for context
                length_function=len,
                separators=["\n\n", "\n", ". ", "! ", "? ", " ", ""]  # Better separators
            )
            
            chunks = text_splitter.split_documents(cleaned_docs)
            
            # Filter out low-quality chunks
            quality_chunks = []
            for i, chunk in enumerate(chunks):
                cleaned_content = self._clean_text(chunk.page_content)
                if cleaned_content and len(cleaned_content) > 100:  # Minimum meaningful length
                    chunk.page_content = cleaned_content
                    chunk.metadata.update({
                        "chunk_id": len(quality_chunks),
                        "source_file": self.book_title,
                        "chunk_size": len(cleaned_content)
                    })
                    quality_chunks.append(chunk)
            
            print(f"✅ Created {len(quality_chunks)} high-quality chunks")
            return quality_chunks
            
        except Exception as e:
            print(f"❌ Error loading PDF: {str(e)}")
            sys.exit(1)
    
    def _create_vector_database(self, chunks: List[Document]) -> None:
        """Create embeddings and store in Chroma database."""
        print("🔤 Creating embeddings with Google Gemini...")
        
        try:
            embeddings = GoogleGenerativeAIEmbeddings(
                model="models/embedding-001",
                google_api_key=os.getenv("GOOGLE_API_KEY")
            )
            
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
            
            if Path(self.db_path).exists():
                shutil.rmtree(self.db_path)
            
            self.vectordb = Chroma.from_documents(
                documents=chunks,
                embedding=embeddings,
                persist_directory=self.db_path
            )
            
            print(f"✅ Created optimized vector database with {len(chunks)} quality chunks")
            
        except Exception as e:
            print(f"❌ Error creating vector database: {str(e)}")
            sys.exit(1)
    
    def _load_existing_database(self) -> None:
        """Load existing Chroma database."""
        try:
            embeddings = GoogleGenerativeAIEmbeddings(
                model="models/embedding-001",
                google_api_key=os.getenv("GOOGLE_API_KEY")
            )
            
            self.vectordb = Chroma(
                persist_directory=self.db_path,
                embedding_function=embeddings
            )
            
            print(f"✅ Loaded existing database from: {self.db_path}")
            
        except Exception as e:
            print(f"❌ Error loading database: {str(e)}")
            sys.exit(1)
    
    def _ingest_documents(self) -> None:
        """Complete document ingestion pipeline."""
        pdf_path = self._find_pdf_file()
        if not pdf_path:
            sys.exit(1)
        
        chunks = self._load_and_split_pdf(pdf_path)
        self._create_vector_database(chunks)
    
    def _setup_chat_components(self) -> None:
        """Setup retriever and LLM for chat."""
        try:
            # Setup retriever with better parameters
            self.retriever = self.vectordb.as_retriever(
                search_type="similarity_score_threshold",  # Only return relevant results
                search_kwargs={
                    "k": 3,  # Fewer, more relevant chunks
                    "score_threshold": 0.3  # Minimum similarity threshold
                }
            )
            
            self.llm = ChatGoogleGenerativeAI(
                model="gemini-1.5-flash",
                temperature=0.2,  # Slightly higher for more natural responses
                google_api_key=os.getenv("GOOGLE_API_KEY")
            )
            
            print("✅ Chat components setup complete (optimized)")
            
        except Exception as e:
            print(f"❌ Error setting up chat components: {str(e)}")
            sys.exit(1)
    
    def _is_question_worth_searching(self, question: str) -> bool:
        """Check if question is worth searching the database."""
        question_lower = question.lower().strip()
        
        # Don't search for greetings or general chat
        greetings = ['hi', 'hello', 'hey', 'good morning', 'good afternoon', 'good evening', 'thanks', 'thank you']
        if question_lower in greetings:
            return False
        
        # Don't search for very short or vague questions
        if len(question_lower) < 5:
            return False
        
        return True
    
    def _create_smart_prompt(self, question: str, context: str, chat_history: str) -> str:
        """Create an optimized prompt."""
        return f"""You are an expert assistant helping someone understand "{self.book_title}". 

CONTEXT FROM THE BOOK:
{context}

PREVIOUS CONVERSATION:
{chat_history}

QUESTION: {question}

INSTRUCTIONS:
- Answer ONLY using the book context provided above
- Be specific and reference the book content
- If the context doesn't contain enough information, say: "I don't have enough information from {self.book_title} to answer that question."
- Keep responses concise and helpful
- For follow-up questions, consider the conversation history

ANSWER:"""
    
    def ask_question(self, question: str) -> str:
        """Process question with smart retrieval and optimized prompting."""
        try:
            # Handle simple greetings without database search
            if not self._is_question_worth_searching(question):
                return f"Hello! I'm here to help you with questions about {self.book_title}. What would you like to know?"
            
            # Retrieve relevant documents
            relevant_docs = self.retriever.invoke(question)
            
            if not relevant_docs:
                return f"I don't have enough information from {self.book_title} to answer that question."
            
            # Create concise context from top results only
            context_parts = []
            for i, doc in enumerate(relevant_docs, 1):
                # Only include the most relevant content
                content = doc.page_content[:500]  # Limit context length
                page_info = f" (Page {doc.metadata.get('page', '?')})" if 'page' in doc.metadata else ""
                context_parts.append(f"[{i}]{page_info}: {content}")
            
            context = "\n\n".join(context_parts)
            
            # Get recent chat history (last 2 exchanges)
            recent_history = self.chat_history[-4:] if self.chat_history else []
            chat_history = "\n".join([f"{msg['role']}: {msg['content']}" for msg in recent_history])
            chat_history = chat_history if chat_history else "No previous conversation."
            
            # Create optimized prompt
            prompt = self._create_smart_prompt(question, context, chat_history)
            
            response = self.llm.invoke([HumanMessage(content=prompt)])
            answer = response.content
            
            # Update chat history
            self.chat_history.append({"role": "user", "content": question})
            self.chat_history.append({"role": "assistant", "content": answer})
            
            # Keep history manageable
            if len(self.chat_history) > 20:
                self.chat_history = self.chat_history[-20:]
            
            return answer
            
        except Exception as e:
            return f"Error processing question: {str(e)}"
    
    def run_chat(self) -> None:
        """Run interactive chat loop."""
        print(f"\n{'='*60}")
        print(f"📚 Welcome to {self.book_title} Q&A System!")
        print(f"{'='*60}")
        print("Ask me specific questions about the book content.")
        print("\nCommands: 'quit', 'clear', 'reingest'")
        print(f"{'='*60}")
        
        while True:
            try:
                user_input = input(f"\n💬 Ask about {self.book_title}: ").strip()
                
                if not user_input:
                    continue
                
                if user_input.lower() in ['quit', 'exit']:
                    print(f"\n👋 Happy reading {self.book_title}!")
                    break
                
                elif user_input.lower() == 'clear':
                    self.chat_history = []
                    print("🧹 Conversation history cleared!")
                    continue
                
                elif user_input.lower() == 'reingest':
                    print("🔄 Re-processing PDF with optimizations...")
                    self._ingest_documents()
                    self._setup_chat_components()
                    print("✅ Re-processing complete!")
                    continue
                
                # Process question
                if self._is_question_worth_searching(user_input):
                    print("🔍 Searching relevant content...")
                
                answer = self.ask_question(user_input)
                print(f"\n📖 {answer}")
                
            except KeyboardInterrupt:
                print(f"\n\n👋 Happy reading {self.book_title}!")
                break
            except EOFError:
                print(f"\n\n👋 Happy reading {self.book_title}!")
                break
            except Exception as e:
                print(f"\n❌ An error occurred: {str(e)}")

def main():
    """Main function."""
    print("🚀 Starting Efficient RAG System...")
    
    try:
        rag_system = EfficientRAGSystem()
        rag_system.run_chat()
    except Exception as e:
        print(f"❌ Failed to start system: {str(e)}")
        sys.exit(1)

if __name__ == "__main__":
    main()