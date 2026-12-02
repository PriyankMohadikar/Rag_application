"""Launch the FastAPI backend with Uvicorn.

    python run_api.py            # http://127.0.0.1:8000/docs
    python run_api.py --reload   # auto-reload on code changes
"""

import argparse

import uvicorn

from app.core import config

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the RAG chatbot API.")
    parser.add_argument("--host", default=config.API_HOST)
    parser.add_argument("--port", type=int, default=config.API_PORT)
    parser.add_argument("--reload", action="store_true")
    args = parser.parse_args()
    uvicorn.run("app.main:app", host=args.host, port=args.port, reload=args.reload)
