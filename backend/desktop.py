"""Local Whisper come app Mac: backend FastAPI in un thread e finestra nativa WebKit.

Avvio: .venv/bin/python -m backend.desktop
"""
import logging
import os
import signal
import socket
import sys
import threading
import time
import urllib.request
from pathlib import Path

import uvicorn
import webview

ROOT = Path(__file__).resolve().parent.parent
APP_NAME = "Local Whisper"
ICON = ROOT / "assets" / "LocalWhisper.icns"
LOG_DIR = ROOT / "logs"

LOADING_HTML = """<!doctype html><html><body style="margin:0;height:100vh;display:flex;
align-items:center;justify-content:center;background:#0b0b12;color:#c4b5fd;
font:15px -apple-system,BlinkMacSystemFont,sans-serif">Avvio di Local Whisper...</body></html>"""

log = logging.getLogger("local-whisper.desktop")


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _brand_macos_process() -> None:
    """Nome e icona corretti nel Dock e nella barra dei menu (altrimenti 'Python')."""
    if sys.platform != "darwin":
        return
    try:
        from AppKit import NSApplication, NSImage
        from Foundation import NSBundle

        info = NSBundle.mainBundle().infoDictionary()
        if info is not None:
            info["CFBundleName"] = APP_NAME
            info["CFBundleDisplayName"] = APP_NAME
        if ICON.is_file():
            image = NSImage.alloc().initWithContentsOfFile_(str(ICON))
            if image is not None:
                NSApplication.sharedApplication().setApplicationIconImage_(image)
    except Exception:  # solo estetica: non deve impedire l'avvio
        log.exception("Impossibile impostare nome/icona")


def _active_jobs() -> int:
    main = sys.modules.get("backend.main")
    if main is None:
        return 0
    return sum(1 for job in list(main.jobs.values()) if main._is_job_active(job))


def _stop_workers() -> None:
    """Annulla i job e termina subito i processi worker (ASR, diarizzazione).

    Con Cmd+Q il processo puo chiudersi prima che uvicorn esegua il lifespan:
    senza questo passaggio i worker (in una sessione propria) resterebbero orfani.
    """
    main = sys.modules.get("backend.main")
    if main is None:
        return
    for job in list(main.jobs.values()):
        if main._is_job_active(job):
            job["cancel_requested"] = True
            job["pause_requested"] = False
    for proc in list(main.job_processes.values()):
        try:
            if proc.poll() is None:
                try:
                    main._signal_process(proc, signal.SIGCONT)
                except ProcessLookupError:
                    pass
                main._terminate_process(proc)
                log.info("Worker %d terminato", proc.pid)
        except Exception:
            log.exception("Impossibile terminare il worker %s", getattr(proc, "pid", "?"))


def main() -> None:
    LOG_DIR.mkdir(exist_ok=True)
    logging.basicConfig(
        filename=LOG_DIR / "app.log",
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    os.chdir(ROOT)
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))

    _brand_macos_process()

    port = int(os.environ.get("LOCAL_WHISPER_PORT") or _free_port())
    url = f"http://127.0.0.1:{port}/"
    server = uvicorn.Server(uvicorn.Config(
        "backend.main:app",
        host="127.0.0.1",
        port=port,
        log_level="warning",
        timeout_graceful_shutdown=10,
    ))
    server_thread = threading.Thread(target=server.run, name="uvicorn", daemon=True)

    window = webview.create_window(
        APP_NAME, html=LOADING_HTML, width=1280, height=860, min_size=(900, 600),
        background_color="#0b0b12",
    )

    def on_closing():
        active = _active_jobs()
        if not active:
            log.info("Chiusura finestra richiesta (nessuna elaborazione attiva)")
            return True
        confirmed = window.create_confirmation_dialog(
            "Elaborazione in corso",
            f"{active} elaborazione/i in corso verranno annullate. Chiudere comunque?",
        )
        log.info(
            "Chiusura finestra con %d elaborazione/i attive: %s",
            active, "confermata" if confirmed else "annullata",
        )
        return confirmed

    window.events.closing += on_closing

    stopped = threading.Event()

    def stop_backend(reason: str) -> None:
        # Chiamata sia dall'evento "closed" sia dopo webview.start(): con Cmd+Q
        # macOS puo terminare il processo prima che webview.start() ritorni.
        if stopped.is_set():
            return
        stopped.set()
        log.info("%s: arresto del backend", reason)
        _stop_workers()
        server.should_exit = True
        if server_thread.is_alive():
            server_thread.join(timeout=15)
        if server_thread.is_alive():
            log.warning("Backend non terminato entro 15 s: uscita forzata")
        else:
            log.info("Backend arrestato")

    window.events.closed += lambda: stop_backend("Finestra chiusa")

    def boot():
        server_thread.start()
        deadline = time.monotonic() + 120
        while time.monotonic() < deadline:
            if server.should_exit or not server_thread.is_alive():
                break
            try:
                with urllib.request.urlopen(f"{url}api/health", timeout=1):
                    window.load_url(url)
                    log.info("Backend pronto su %s", url)
                    return
            except OSError:
                time.sleep(0.2)
        log.error("Backend non avviato")
        window.load_html(
            "<body style='font:15px -apple-system;padding:2em'>Il backend non si è avviato. "
            f"Controlla i log in {LOG_DIR}.</body>"
        )

    webview.settings["ALLOW_DOWNLOADS"] = True
    webview.settings["OPEN_EXTERNAL_LINKS_IN_BROWSER"] = True
    log.info("Avvio Local Whisper (pid %d, porta %d)", os.getpid(), port)
    webview.start(boot)

    # Finestra chiusa: arresto ordinato (il lifespan termina i worker attivi).
    stop_backend("Interfaccia terminata")


def run() -> None:
    try:
        main()
    except SystemExit:
        raise
    except BaseException:
        log.exception("Errore non gestito: Local Whisper si chiude")
        raise


if __name__ == "__main__":
    run()
