# RAG Chatbot

A modular Retrieval-Augmented Generation (RAG) chatbot built with **LangChain**, **Streamlit**, **OpenAI** (`gpt-5.4-mini` and `text-embedding-3-small`), **Pinecone**, **Neon (PostgreSQL)**, and **LlamaParse**.

## Project Structure

```text
rag_chatbot/
├── .env                      # Real API keys (not committed)
├── .env.example              # Empty environment template
├── .gitignore                # Ignores .env, .rag-chatbot/, __pycache__/
├── requirements.txt          # Pinned Python dependencies
├── README.md
├── app.py                    # Streamlit UI (Chat and Upload tabs)
├── config/
│   └── settings.py           # Loads .env, validates keys, holds model/index defaults
├── ingestion/
│   ├── parser.py             # LlamaParse PDF -> markdown LangChain Documents
│   ├── chunker.py            # RecursiveCharacterTextSplitter chunking
│   └── pipeline.py           # Parse -> chunk -> embed -> Pinecone + Neon metadata
├── retrieval/
│   ├── embeddings.py         # OpenAI text-embedding-3-small setup
│   ├── vector_store.py       # Pinecone connection, upsert, and similarity search
│   └── retriever.py          # Top-k retriever helper
├── generation/
│   ├── llm.py                # OpenAI gpt-5.4-mini setup
│   ├── prompts.py            # Grounded RAG prompt templates
│   └── chain.py              # LangChain RAG chain (retrieve -> prompt -> answer)
├── storage/
│   ├── database.py           # Neon PostgreSQL connection & table creation
│   └── chat_history.py       # Save/load chat messages and document metadata
├── data/
│   └── documents/            # Source PDF files
└── tests/
    └── test_pipeline.py      # Unit tests for config, ingestion, retrieval, and chain
```

## Setup

### 1. Create and activate the virtual environment

```bash
python -m venv .rag-chatbot
source .rag-chatbot/bin/activate
```

On Windows PowerShell:

```powershell
.rag-chatbot\Scripts\Activate.ps1
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Configure environment variables

Copy `.env.example` to `.env` and fill in your credentials:

```env
OPENAI_API_KEY=
PINECONE_API_KEY=
PINECONE_INDEX_NAME=rag-chatbot
NEON_DATABASE_URL=
LLAMA_PARSE_KEY=
```

Tables (`chat_messages` and `documents`) are created automatically in Neon on first run. If the Pinecone index does not exist yet, it is created automatically as a serverless cosine index (1536 dimensions).

## Adding PDFs

You can ingest PDFs in either of two ways:

1. **Via the Streamlit app**: Open the **Upload** tab, select a PDF, and click **Upload & Ingest**. The file is saved to `data/documents/`, its chunks are embedded and stored in Pinecone, and its metadata (`file_name`, `chunk_count`, `uploaded_at`) is saved to Neon.
2. **Via the CLI pipeline**: Place PDF files in `data/documents/` and run:

```bash
python -m ingestion.pipeline
```

## Running the App

```bash
streamlit run app.py
```

The app opens with two tabs:

- **Chat**: Ask questions answered strictly from your uploaded documents. Previous chat history is loaded from Neon automatically on startup.
- **Upload**: Upload and ingest PDF files directly into Pinecone and Neon.

## Running Tests

```bash
pytest
```
