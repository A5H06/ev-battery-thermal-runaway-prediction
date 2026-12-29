"""Starts the whole project: both models, the backend and the dashboard.

Run from the project folder:
    python run.py

Your browser then opens http://127.0.0.1:8000. Press Ctrl+C to stop.

Options:
    --port 8001     use another port, if 8000 is taken
    --no-browser    do not open the browser
"""
import argparse
import json
import os
import shutil
import socket
import subprocess
import sys
import threading
import time
import urllib.request
import webbrowser
from importlib.util import find_spec
from pathlib import Path

ROOT = Path(__file__).resolve().parent
FRONTEND = ROOT / "frontend"
BUILT_PAGE = FRONTEND / "dist/index.html"
HOST = "127.0.0.1"                                  # this computer only, not the network
NEEDED = ["fastapi", "uvicorn", "python_multipart", "numpy", "pandas"]     # a missing model package is reported on the page


def check_packages() -> None:
    missing = [name for name in NEEDED if find_spec(name) is None]
    if missing:
        sys.exit(f"Missing Python packages: {', '.join(missing)}.\n"
                 "Install them with: python -m pip install -r backend/requirements.txt")


def port_is_free(port: int) -> bool:
    with socket.socket() as s:
        if os.name != "nt":
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            s.bind((HOST, port))
        except OSError:
            return False
    return True


def is_this_project(port: int) -> bool:
    """Is the program on this port our own backend?"""
    try:
        with urllib.request.urlopen(f"http://{HOST}:{port}/health", timeout=3) as response:
            return "history_available" in json.load(response)
    except (OSError, ValueError):
        return False


def dashboard_is_current() -> bool:
    if not BUILT_PAGE.is_file():
        return False
    files = [*(FRONTEND / "src").rglob("*"), *(FRONTEND / name for name in
             ("index.html", "package.json", "package-lock.json", "vite.config.js"))]
    return max(f.stat().st_mtime for f in files) <= BUILT_PAGE.stat().st_mtime


def build_dashboard() -> None:
    """Turns the React code into plain files that the backend can serve."""
    npm = shutil.which("npm.cmd" if os.name == "nt" else "npm")
    if npm:
        print("Building the dashboard. The first time can take a few minutes.", flush=True)
        steps = (["install", "--no-audit", "--no-fund"], ["run", "build"])
        if all(subprocess.run([npm, *step], cwd=FRONTEND).returncode == 0 for step in steps):
            return
        problem = "The dashboard could not be built. The messages above say why."
    else:
        problem = "Node.js was not found. Install version 24 from https://nodejs.org, then open a new terminal."
    if not BUILT_PAGE.is_file():
        sys.exit(problem)
    print(f"{problem}\nUsing the dashboard from the last successful build.", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Starts the models, the backend and the dashboard.")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--no-browser", action="store_true", help="do not open the browser")
    options = parser.parse_args()
    address = f"http://{HOST}:{options.port}"

    check_packages()
    if not port_is_free(options.port):
        if not is_this_project(options.port):
            sys.exit(f"Port {options.port} is used by another program. Try: python run.py --port {options.port + 1}")
        print(f"Already running at {address}")
        if not options.no_browser:
            webbrowser.open(address)
        return
    if not dashboard_is_current():
        build_dashboard()

    print("Loading both models...", flush=True)
    import uvicorn
    from backend.main import app
    server = uvicorn.Server(uvicorn.Config(app, host=HOST, port=options.port, log_level="warning"))

    def announce() -> None:
        while not server.started:
            time.sleep(0.1)
        print(f"\nThe dashboard is running at {address}\nPress Ctrl+C to stop.", flush=True)
        if not options.no_browser:
            webbrowser.open(address)

    threading.Thread(target=announce, daemon=True).start()
    try:
        server.run()
    except KeyboardInterrupt:
        pass
    print("Stopped.")


if __name__ == "__main__":
    main()
