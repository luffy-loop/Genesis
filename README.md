# ACADEMIA AI

ACADEMIA AI checks the supplied KLH academic regulations first. The backend extracts and chunks the PDF, embeds each chunk, persists vectors in FAISS, and retrieves relevant passages for each question. Document-supported answers cite the PDF page. If the PDF does not answer the question, Gemini Search can provide a separate external research response with linked web sources, preferring official institutional sources for comparisons. External responses are explicitly labeled as not being KLH policy. If web search is over quota, the backend attempts a general-model response and labels it unverified; if Gemini text generation is also unavailable, it reports the service error rather than inventing an answer.

The regulations file lives at `backend\data\KLH_Document.pdf`. The hackathon statement is not ingested as an academic source.

## Requirements

- Node.js 18+
- Python 3.11+
- A Gemini API key with access to a text-generation model; Gemini Search access is needed for sourced external answers

## Setup

From the project root, copy `.env.example` to `.env` and set `GEMINI_API_KEY`. Keep `.env` private; it is ignored by Git.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r backend\requirements-dev.txt
npm install
```

In one terminal, run the API:

```powershell
$env:PYTHONPATH = (Resolve-Path backend).Path
python -m uvicorn app.main:app --app-dir backend --reload --port 8000
```

In another terminal, run the web app:

```powershell
npm run dev
```

Open `http://localhost:5173`. On the first configured API startup, the backend extracts the source PDF, creates the FAISS index using Gemini embeddings, and persists the index and chunk metadata under `backend\data\index`. Later starts reuse the index unless the source PDF or embedding model changes.

The UI reports setup state at `/api/health`. Without a valid key or a readable regulations PDF, `/api/ask` returns an explicit service error instead of placeholder answers. During local development, Vite proxies `/api` requests to `http://127.0.0.1:8000`. Configure `VITE_API_BASE_URL` only if the API is hosted at a different URL.

## Deploy on Vercel

The root `vercel.json` configures a Vercel Services deployment: the Vite frontend serves normal page requests, and `/api/*` is routed to the FastAPI backend. Import this repository into Vercel and add `GEMINI_API_KEY` as an environment variable for Production and Preview deployments. Do not put the key in `vercel.json`, source files, or Git.

The backend uses `/tmp/academia-ai-index` for its FAISS index on Vercel because serverless deployments do not provide persistent writable project storage. The index is created from `backend/data/KLH_Document.pdf` as backend instances start.

## Validation

```powershell
$env:PYTHONPATH = (Resolve-Path backend).Path
python -m pytest backend\tests -q
npm run build
```

Live Gemini answer-generation tests require a configured API key. The source citations use the PDF viewer's 1-based page index, so “View source” opens the exact referenced PDF page.
