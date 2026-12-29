"""Serves the finished dashboard, so that one address runs everything."""
import mimetypes
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles

# Some Windows computers are set to call .js files plain text. Browsers then refuse to run them.
mimetypes.add_type("text/javascript", ".js")
mimetypes.add_type("text/css", ".css")


def add_dashboard(app: FastAPI, folder: Path) -> None:
    """`folder` is what `npm run build` makes. Without it, the address opens the API page instead."""
    page = folder / "index.html"

    @app.get("/", include_in_schema=False)
    def home():
        if page.is_file():
            return FileResponse(page, headers={"Cache-Control": "no-cache"})    # never show an old version after an update
        return RedirectResponse("/docs")

    app.mount("/assets", StaticFiles(directory=folder / "assets", check_dir=False))
