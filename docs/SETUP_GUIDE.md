# Setup & Onboarding Guide

## Prerequisites

- **Node.js** (LTS) + **VS Code** — for extension development
- **Python 3.10+** — for the backend
- **Ollama** — [install instructions](https://ollama.com/download) for your OS
- After installing Ollama, pull the models:
  ```bash
  ollama pull qwen2.5-coder:3b
  ollama pull qwen2.5-coder:7b   # optional, for stronger machines
  ```

## Embedding Model (First Run Only)

The backend auto-downloads `jina-embeddings-v2-base-code` (~650MB) from Hugging Face the first time ingestion runs — this needs internet access once. After that first download it's cached locally and every subsequent run is fully offline, same as the LLM. Don't confuse this with the project's "no code leaves your machine" claim — that's about inference, not initial model provisioning.

## Repo Structure

```
offline-rag-codebase-assistant/
├── extension/              # VS Code extension (TypeScript)
├── backend/                # Python FastAPI backend
│   ├── ingestion/
│   ├── retrieval/
│   ├── generation/
│   ├── api/
│   ├── eval/
│   ├── requirements.txt
│   └── main.py
├── docs/
├── README.md
└── .gitignore
```

## Backend Setup

```bash
cd backend
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
uvicorn main:app --reload --port 8000
```

Verify it's running:
```bash
curl http://localhost:8000/health
```

## Extension Setup

```bash
cd extension
npm install
```

Open the `extension/` folder in VS Code and press `F5` to launch an Extension Development Host window with the extension loaded.

## Running End-to-End Locally

1. Make sure Ollama is running (`ollama serve`, or it may already be running as a background service)
2. Start the backend (`uvicorn main:app --reload --port 8000`)
3. Launch the extension via `F5` in VS Code
4. Open a JS/TS project in the Extension Development Host window
5. Open the chat panel and ask a question — first run will trigger initial indexing

## `.gitignore` Essentials (Backend Ingestion)

The ingestion step must exclude the following when walking a target codebase — this isn't optional, it will break on any real repo otherwise:
- `node_modules/`
- `dist/`, `build/`
- `.git/`
- Anything matched by the target repo's own `.gitignore`

## Common Issues

| Symptom | Likely Cause | Fix |
|---|---|---|
| `/health` reports Ollama unreachable | Ollama not running | Run `ollama serve` or check it's installed correctly |
| Extension shows "model not found" | Model not pulled | Extension should auto-pull; if not, run `ollama pull qwen2.5-coder:3b` manually |
| Indexing takes forever on a small repo | `node_modules` not excluded | Check ingestion exclude rules are active |
| Port 8000 already in use | Another process on that port | Change `--port` or kill the conflicting process |
| First ingestion run hangs or fails | Embedding model still downloading, or no internet on first run | Check for a Hugging Face download in progress; ensure internet access for this one-time download |
