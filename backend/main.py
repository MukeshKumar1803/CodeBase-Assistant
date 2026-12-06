"""
Entrypoint. Run with:
    uvicorn main:app --reload --port 8000

See docs/API_CONTRACT.md for the four endpoints this exposes, and
config.py for the MOCK_MODE toggle that's on by default in Phase 0.
"""

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

import config
from api.routes import router


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup / shutdown lifecycle (replaces deprecated @app.on_event)."""
    mode = "MOCK" if (config.MOCK_INGESTION and config.MOCK_RETRIEVAL and config.MOCK_GENERATION) else "PARTIAL/REAL"
    print(f"[startup] backend ready on :{config.PORT} — mode: {mode}")
    print(f"[startup]   MOCK_INGESTION={config.MOCK_INGESTION} MOCK_RETRIEVAL={config.MOCK_RETRIEVAL} MOCK_GENERATION={config.MOCK_GENERATION}")

    # Eagerly open the Chroma collection so the first /reindex call
    # doesn't eat a cold-start penalty for persistent-client init.
    if not config.MOCK_INGESTION:
        from ingestion.indexer import init_collection
        init_collection()
        print("[startup]   Chroma collection initialized")

    # Pre-flight check: is Ollama running and the model pulled?
    if not config.MOCK_GENERATION:
        from generation.ollama_client import preflight_check
        check = await preflight_check()
        if check.get("error"):
            print(f"[startup]   WARNING: {check['error']}")
            print("[startup]   The server will still start, but /query will return errors until this is fixed.")
        else:
            print(f"[startup]   Ollama OK - model '{config.GENERATION_MODEL_DEFAULT}' available")

    yield  # <- app runs here
    # Shutdown: nothing to clean up for now.


app = FastAPI(title="Offline RAG Codebase Assistant — Backend", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(router)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host=config.HOST, port=config.PORT, reload=True)
