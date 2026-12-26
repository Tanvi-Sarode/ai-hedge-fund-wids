"""Where our MCP servers live.

- sys.executable = the Python of your venv, so the servers get the same packages as you
  (this avoids most 'module not found' errors, especially on Windows).
- env=os.environ passes your environment (proxy settings, certificates) to the servers.
  Without it they start with an almost empty environment.
"""
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def _server(file: str) -> dict:
    return {"command": sys.executable, "args": [str(HERE / file)], "transport": "stdio", "env": {**os.environ, "PYTHONIOENCODING": "utf-8"}}


SERVERS = {
    "technical": _server("technical_server.py"),
    "sentiment": _server("sentiment_server.py"),
}
