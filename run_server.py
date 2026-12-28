"""Launch the Cricket Highlight Generation Admin Dashboard server."""

from __future__ import annotations

import os
import signal
import uvicorn


_sigint_count = 0


def _on_signal(_signum, _frame) -> None:
    global _sigint_count
    _sigint_count += 1
    if _sigint_count >= 2:
        os._exit(130)
    raise KeyboardInterrupt


def main() -> None:
    signal.signal(signal.SIGINT, _on_signal)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, _on_signal)
    try:
        uvicorn.run(
            "app.main:app",
            host="127.0.0.1",
            port=8000,
            reload=False,
            log_level="info",
            timeout_graceful_shutdown=2,
        )
    except (KeyboardInterrupt, SystemExit):
        pass
    finally:
        # Ensure hanging non-daemon worker threads never freeze Ctrl+C on Windows
        os._exit(0)


if __name__ == "__main__":
    main()
