from __future__ import annotations

import os
import socket
import sys
from pathlib import Path


def _get_base_dir() -> Path:
    if getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"):
        return Path(sys._MEIPASS)
    return Path(__file__).resolve().parent


def _find_free_port(preferred: int = 8501) -> int:
    for port in range(preferred, preferred + 50):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            if sock.connect_ex(("127.0.0.1", port)) != 0:
                return port
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def main() -> None:
    base_dir = _get_base_dir()
    os.chdir(base_dir)
    if str(base_dir) not in sys.path:
        sys.path.insert(0, str(base_dir))

    app_path = base_dir / "app.py"
    port = _find_free_port(8501)

    print("=" * 64)
    print("Smart Tourist Attraction Knowledge System (AIML-072)")
    print(f"Starting Streamlit server at http://localhost:{port}")
    print("Press Ctrl+C in this window to stop the application.")
    print("=" * 64)

    import streamlit.web.cli as stcli

    sys.argv = [
        "streamlit",
        "run",
        str(app_path),
        "--global.developmentMode=false",
        f"--server.port={port}",
        "--server.address=127.0.0.1",
        "--server.headless=false",
        "--browser.gatherUsageStats=false",
    ]
    sys.exit(stcli.main())


if __name__ == "__main__":
    main()
