"""Backend for the EV battery thermal runaway project.

To start everything, use run.py in the project folder. To start only the backend:
    python backend/main.py

Then open http://127.0.0.1:8000/docs to try every endpoint in the browser.
"""
import logging
import sys
from contextlib import asynccontextmanager
from pathlib import Path

import uvicorn
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))    # the project folder
from backend.config import DASHBOARD_DIR, DISCLAIMER, FRONTEND_ORIGINS, HOST, PORT  # noqa: E402
from backend.routes import data, information, predictions, vehicle  # noqa: E402
from backend.routes.dashboard import add_dashboard  # noqa: E402
from backend.services.models import load_all  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")


@asynccontextmanager
async def lifespan(_: FastAPI):
    load_all()          # once, when the server starts
    yield


app = FastAPI(title="EV Battery Thermal Runaway API", version="1.0.0", description=DISCLAIMER, lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=FRONTEND_ORIGINS, allow_methods=["GET", "POST"], allow_headers=["*"])
for part in (predictions, information, data, vehicle):
    app.include_router(part.router)
add_dashboard(app, DASHBOARD_DIR)


@app.exception_handler(RequestValidationError)
async def explain_bad_request(_: Request, error: RequestValidationError) -> JSONResponse:
    """One readable sentence for the first few problems, instead of FastAPI's long technical list."""
    problems = error.errors()
    texts = [f"{'.'.join(str(p) for p in e['loc'] if p != 'body') or 'request'}: {e['msg']}" for e in problems[:3]]
    if len(problems) > 3:
        texts.append(f"and {len(problems) - 3} more")
    return JSONResponse({"detail": "; ".join(texts)}, status_code=422)


if __name__ == "__main__":
    uvicorn.run(app, host=HOST, port=PORT)
