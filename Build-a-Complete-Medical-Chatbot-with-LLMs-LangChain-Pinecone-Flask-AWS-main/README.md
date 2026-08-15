# Local Medical RAG Chatbot

This project is a fully local medical document chatbot built with Flask, LangChain, Ollama, Hugging Face embeddings, and ChromaDB.

It now supports:

- local LLM chat with Ollama, so no OpenAI or Pinecone API keys are required
- local ChromaDB indexing for uploaded PDF documents
- document upload, replace, delete, reindex, snapshots, and restore flows
- conversation memory and document-aware follow-up questions
- multilingual replies with `Auto`, `English`, and `Hindi` response modes
- clear source citations with expandable retrieved evidence chunks
- stronger medical safety disclaimers and urgent-care warnings
- admin dashboard with document history, model selection, query logs, and health details
- streaming chat responses and chat export
- optional OCR for scanned PDFs
- local evaluation scaffolding and automated tests

## Tech Stack

- Python
- Flask
- LangChain
- Ollama
- Hugging Face sentence-transformers embeddings
- ChromaDB

## Project Structure

- `app.py`: Flask app, routes, session memory, admin flows, health endpoints
- `store_index.py`: rebuild the local ChromaDB collection from `data/`
- `src/helper.py`: PDF extraction, metadata, chunking, optional OCR helpers
- `src/prompt.py`: medical safety prompt and answer structure
- `src/services.py`: document management, snapshots, query logging, RAG chat service
- `templates/chat.html`: chat UI and admin dashboard
- `static/style.css`: application styling
- `tests/test_app.py`: Flask endpoint tests
- `evals/run_local_eval.py`: starter local RAG evaluation script

## Local Setup

### 1. Open the project folder

```powershell
cd "C:\Users\ishan\Downloads\Build-a-Complete-Medical-Chatbot-with-LLMs-LangChain-Pinecone-Flask-AWS-main (1)\Build-a-Complete-Medical-Chatbot-with-LLMs-LangChain-Pinecone-Flask-AWS-main"
```

### 2. Create and activate a virtual environment

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```powershell
pip install -r requirements.txt
```

### 4. Install Ollama

Install Ollama from [ollama.com/download](https://ollama.com/download), then pull a model:

```powershell
ollama pull llama3.2
```

### 5. Create a `.env` file

```ini
OLLAMA_BASE_URL="http://localhost:11434"
OLLAMA_MODEL="llama3.2"
COLLECTION_NAME="medical-chatbot"
EMBEDDING_MODEL_NAME="sentence-transformers/all-MiniLM-L6-v2"
LOG_LEVEL="INFO"
FLASK_SECRET_KEY="replace-this-for-shared-deployments"
CHAT_HISTORY_LIMIT="12"
RATE_LIMIT_REQUESTS="15"
RATE_LIMIT_WINDOW_SECONDS="60"
ADMIN_PASSWORD=""
APP_USERS_JSON=""
DEFAULT_RESPONSE_LANGUAGE="auto"
ENABLE_OCR="false"
TESSERACT_CMD=""
POPPLER_PATH=""
```

Notes:

- Leave `ADMIN_PASSWORD` empty for an open local admin panel.
- Use `DEFAULT_RESPONSE_LANGUAGE` to start the app in `auto`, `english`, or `hindi` mode.
- Use `APP_USERS_JSON` if you want named viewer/editor/admin users instead of a single fallback admin password.
- Set `ADMIN_PASSWORD` if you want uploads, reindexing, snapshots, and document deletion to require login.
- Keep `ENABLE_OCR="false"` unless you also install Tesseract OCR and Poppler on your machine.

### 6. Build the local index

```powershell
python store_index.py
```

### 7. Start the app

```powershell
python app.py
```

Open [http://localhost:8080](http://localhost:8080).

## Optional OCR Setup

OCR is only needed for scanned PDFs that do not contain extractable text.

Install these external tools first:

- [Tesseract OCR](https://github.com/tesseract-ocr/tesseract)
- [Poppler for Windows](https://github.com/oschwartz10612/poppler-windows/releases)

Then set:

```ini
ENABLE_OCR="true"
TESSERACT_CMD="C:\Program Files\Tesseract-OCR\tesseract.exe"
POPPLER_PATH="C:\path\to\poppler\Library\bin"
```

## Main Features

### Chat Experience

- session-based conversation memory
- streaming chat responses
- quick prompts
- chat export to Markdown
- response language selector with automatic Hindi detection
- optional debug mode that shows retrieval details

### RAG and Safety

- local ChromaDB vector search
- inline source citations with page numbers
- retrieved evidence snippets shown in the UI
- fallback answers when the evidence is weak
- clarification prompts for vague follow-up questions
- urgent-care warnings for emergency symptoms
- structured medical answer format

### Admin and Documents

- upload one or more PDFs
- replace existing PDFs
- delete outdated documents
- reindex documents from the UI or CLI
- view document metadata, summaries, OCR usage, and indexing status
- create and restore local snapshots
- query log summaries and recent questions
- model selector for installed Ollama models

## Useful Endpoints

- `GET /health`
- `GET /health/ready`
- `GET /documents`
- `POST /documents/upload`
- `POST /documents/sync`
- `POST /documents/reindex`
- `GET /admin/dashboard`
- `GET /chat/history`
- `GET /chat/export`

## Testing

Run the Flask test suite:

```powershell
python -m pytest -q
```

Run the starter local evaluation set:

```powershell
python evals/run_local_eval.py
```

This writes results to `evals/last_eval_results.json`.

The eval set now includes:

- English grounding checks
- Hindi reply checks
- clarification-style follow-up questions
- urgent-warning and weak-evidence behaviors

## Troubleshooting

- If chat is not ready, make sure Ollama is running and `ollama pull llama3.2` has completed.
- If `/health/ready` returns `not_ready`, check both the Ollama model and whether `python store_index.py` has been run.
- If uploads fail for scanned PDFs, either enable OCR correctly or use PDFs that contain selectable text.
- If you change files in `data/` manually, rebuild the index with `python store_index.py`.

## CI/CD Note

The repository still includes GitHub Actions and Docker support. The current application health endpoints are:

- `GET /health`
- `GET /health/ready`
