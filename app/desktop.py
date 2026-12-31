from __future__ import annotations

import asyncio
import json
import logging
import os
import subprocess
import sys
import tempfile
import threading
import time
from collections import deque
from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import uvicorn

from . import main as app_main
from .config import resolve_settings_file
from .plugin_loader import PluginHost


APP_DIR_NAME = "covas-plugin-host"
DEFAULT_DESKTOP_HOST = "127.0.0.1"
DEFAULT_DESKTOP_PORT = 8000


@dataclass(frozen=True)
class DesktopPaths:
    data_dir: Path
    settings_file: Path
    plugins_dir: Path


@dataclass
class HostControllerState:
    state: str = "stopped"
    bind_host: str = DEFAULT_DESKTOP_HOST
    port: int = DEFAULT_DESKTOP_PORT
    listening_url: str = f"http://{DEFAULT_DESKTOP_HOST}:{DEFAULT_DESKTOP_PORT}"
    bind_address: str = f"{DEFAULT_DESKTOP_HOST}:{DEFAULT_DESKTOP_PORT}"
    settings_file: Path = field(default_factory=lambda: Path("settings.json"))
    plugins_dir: Path = field(default_factory=lambda: Path("plugins"))
    config: dict[str, Any] = field(default_factory=dict)
    plugins: list[dict[str, Any]] = field(default_factory=list)
    loaded_providers: list[dict[str, Any]] = field(default_factory=list)
    failed_plugins: list[dict[str, Any]] = field(default_factory=list)
    readiness: dict[str, bool] = field(
        default_factory=lambda: {"stt": False, "tts": False, "embedding": False}
    )
    error: str | None = None
    logs: list[str] = field(default_factory=list)
    pid: int | None = None


def default_desktop_data_dir() -> Path:
    if sys.platform == "win32":
        base = os.environ.get("APPDATA")
        root = Path(base) if base else Path.home() / "AppData" / "Roaming"
        return root / APP_DIR_NAME
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / APP_DIR_NAME
    xdg_data = os.environ.get("XDG_DATA_HOME")
    root = Path(xdg_data) if xdg_data else Path.home() / ".local" / "share"
    return root / APP_DIR_NAME


def resolve_desktop_paths(
    *,
    settings_file: str | Path | None = None,
    plugins_dir: str | Path | None = None,
    data_dir: str | Path | None = None,
) -> DesktopPaths:
    resolved_data_dir = Path(data_dir) if data_dir is not None else default_desktop_data_dir()

    if settings_file is not None:
        resolved_settings = Path(settings_file)
    elif os.getenv("COVAS_SETTINGS_FILE"):
        resolved_settings = Path(os.environ["COVAS_SETTINGS_FILE"])
    else:
        resolved_settings = resolved_data_dir / "settings.json"

    if plugins_dir is not None:
        resolved_plugins = Path(plugins_dir)
    elif os.getenv("COVAS_PLUGINS_DIR"):
        resolved_plugins = Path(os.environ["COVAS_PLUGINS_DIR"])
    else:
        resolved_plugins = resolved_data_dir / "plugins"

    return DesktopPaths(
        data_dir=resolved_data_dir.expanduser(),
        settings_file=resolved_settings.expanduser(),
        plugins_dir=resolved_plugins.expanduser(),
    )


def ensure_desktop_paths(paths: DesktopPaths) -> None:
    paths.settings_file.parent.mkdir(parents=True, exist_ok=True)
    if not paths.settings_file.exists():
        paths.settings_file.write_text("{}\n", encoding="utf-8")
    paths.plugins_dir.mkdir(parents=True, exist_ok=True)


def open_folder(path: str | Path) -> Path:
    target = Path(path).expanduser()
    target.mkdir(parents=True, exist_ok=True)
    resolved = target.resolve()
    if sys.platform == "win32":
        os.startfile(str(resolved))  # type: ignore[attr-defined]
    elif sys.platform == "darwin":
        subprocess.Popen(["open", str(resolved)])
    else:
        subprocess.Popen(["xdg-open", str(resolved)])
    return resolved


def format_listening_url(bind_host: str, port: int) -> str:
    cleaned = (bind_host or DEFAULT_DESKTOP_HOST).strip()
    if cleaned in {"", "0.0.0.0"}:
        return f"http://127.0.0.1:{port}"
    if cleaned == "::":
        return f"http://[::1]:{port}"
    if ":" in cleaned and not cleaned.startswith("["):
        return f"http://[{cleaned}]:{port}"
    return f"http://{cleaned}:{port}"


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2) + "\n"
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.stem}-", dir=str(path.parent))
    try:
        if os.name == "posix":
            try:
                os.chmod(tmp_name, 0o600)
            except OSError:
                pass
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def build_runtime_snapshot(
    *,
    bind_host: str,
    port: int,
    settings_file: Path,
    settings: dict[str, Any],
    plugin_host: PluginHost,
) -> dict[str, Any]:
    configured_models = {
        "stt": settings.get("stt", {}).get("provider") if isinstance(settings.get("stt"), dict) else None,
        "tts": settings.get("tts", {}).get("provider") if isinstance(settings.get("tts"), dict) else None,
        "embedding": (
            settings.get("embedding", {}).get("provider")
            if isinstance(settings.get("embedding"), dict)
            else None
        ),
    }
    ready = all(
        getattr(plugin_host, f"{kind}_model") is not None
        for kind, provider in configured_models.items()
        if provider
    )

    loaded_providers_list = [
        {
            "id": prov.canonical_id,
            "kind": prov.kind,
            "plugin": prov.plugin_slug,
            "plugin_guid": prov.plugin_guid,
            "plugin_name": prov.plugin_name,
            "model": prov.provider_id,
            "label": prov.label,
            "concurrency": prov.pool.size,
        }
        for prov in plugin_host.loaded_providers.values()
    ]

    plugins_list: list[dict[str, Any]] = []
    for loaded in plugin_host.plugins:
        registered = [
            {
                "id": str(p.get("id") or ""),
                "kind": str(p.get("kind") or ""),
                "label": str(p.get("label") or p.get("id") or ""),
            }
            for p in (loaded.plugin.model_providers or [])
        ]
        active = [
            entry
            for entry in loaded_providers_list
            if entry["plugin_guid"] == loaded.manifest.guid
        ]
        plugins_list.append(
            {
                "slug": loaded.slug,
                "folder": str(loaded.folder),
                "name": loaded.manifest.name or loaded.slug,
                "guid": loaded.manifest.guid,
                "version": loaded.manifest.version,
                "author": loaded.manifest.author,
                "description": loaded.manifest.description,
                "entrypoint": loaded.manifest.entrypoint,
                "registered_providers": registered,
                "active_providers": active,
            }
        )

    raw_plugins_dir = settings.get("plugins_dir") or ""
    plugins_dir_str = str(Path(raw_plugins_dir).expanduser().resolve()) if raw_plugins_dir else ""

    return {
        "state": "running" if ready else "degraded",
        "bind_host": bind_host,
        "port": port,
        "bind_address": f"{bind_host}:{port}",
        "listening_url": format_listening_url(bind_host, port),
        "settings_file": str(settings_file.expanduser().resolve()),
        "plugins_dir": plugins_dir_str,
        "config": deepcopy(settings),
        "plugins": plugins_list,
        "loaded_providers": loaded_providers_list,
        "failed_plugins": deepcopy(plugin_host.failed_plugins),
        "readiness": {
            "stt": plugin_host.stt_model is not None,
            "tts": plugin_host.tts_model is not None,
            "embedding": plugin_host.embedding_model is not None,
        },
        "error": None,
    }


def _build_error_snapshot(
    *,
    bind_host: str,
    port: int,
    settings_file: Path,
    plugins_dir: Path,
    error: str,
) -> dict[str, Any]:
    return {
        "state": "error",
        "bind_host": bind_host,
        "port": port,
        "bind_address": f"{bind_host}:{port}",
        "listening_url": format_listening_url(bind_host, port),
        "settings_file": str(settings_file.expanduser().resolve()),
        "plugins_dir": str(plugins_dir.expanduser().resolve()),
        "config": {},
        "plugins": [],
        "loaded_providers": [],
        "failed_plugins": [],
        "readiness": {"stt": False, "tts": False, "embedding": False},
        "error": error,
    }


class _StartupErrorCollector(logging.Handler):
    def __init__(self) -> None:
        super().__init__(level=logging.ERROR)
        self.messages: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        try:
            self.messages.append(record.getMessage())
        except Exception:
            pass


class _NotifyingUvicornServer(uvicorn.Server):
    def __init__(
        self,
        config: uvicorn.Config,
        *,
        status_file: Path | None,
        settings_file: Path,
        default_plugins_dir: Path,
    ) -> None:
        super().__init__(config)
        self._status_file = status_file
        self._settings_file = settings_file
        self._default_plugins_dir = default_plugins_dir
        self.startup_error: str | None = None

    def _write_error(self, message: str) -> None:
        self.startup_error = message
        if self._status_file is None:
            return
        _atomic_write_json(
            self._status_file,
            _build_error_snapshot(
                bind_host=self.config.host,
                port=self.config.port,
                settings_file=self._settings_file,
                plugins_dir=self._default_plugins_dir,
                error=message,
            ),
        )

    def _bound_host_port(self) -> tuple[str, int]:
        servers = getattr(self, "servers", None) or []
        for server in servers:
            sockets = getattr(server, "sockets", None) or []
            for sock in sockets:
                try:
                    sockname = sock.getsockname()
                    if isinstance(sockname, tuple) and len(sockname) >= 2:
                        return str(sockname[0]), int(sockname[1])
                except OSError:
                    continue
        return self.config.host, self.config.port

    async def startup(self, sockets: list[Any] | None = None) -> None:
        collector = _StartupErrorCollector()
        uvicorn_error_logger = logging.getLogger("uvicorn.error")
        uvicorn_error_logger.addHandler(collector)
        try:
            await super().startup(sockets=sockets)
        except SystemExit:
            detail = (
                getattr(app_main.app.state, "startup_error", None)
                or (collector.messages[-1] if collector.messages else None)
                or f"Server failed to bind {self.config.host}:{self.config.port}"
            )
            self._write_error(str(detail))
            raise
        except Exception as exc:
            detail = getattr(app_main.app.state, "startup_error", None) or str(exc)
            self._write_error(str(detail))
            raise
        finally:
            uvicorn_error_logger.removeHandler(collector)

        if self.should_exit or not self.started:
            detail = (
                getattr(app_main.app.state, "startup_error", None)
                or (collector.messages[-1] if collector.messages else None)
                or "Plugin host failed during startup"
            )
            self._write_error(str(detail))
            return

        if self._status_file is not None and app_main.host is not None:
            bound_host, bound_port = self._bound_host_port()
            # Keep configured bind_host when user specified 0.0.0.0 / localhost etc.,
            # while always using the real bound port (especially when port=0).
            effective_bind_host = self.config.host or bound_host
            snapshot = build_runtime_snapshot(
                bind_host=effective_bind_host,
                port=bound_port,
                settings_file=resolve_settings_file(self._settings_file),
                settings=app_main.settings,
                plugin_host=app_main.host,
            )
            _atomic_write_json(self._status_file, snapshot)


def _ensure_std_streams() -> None:
    """Prevent crashes under PyInstaller --noconsole on Windows when stdio is None."""
    if sys.stdout is None:
        sys.stdout = open(os.devnull, "w", encoding="utf-8")
    if sys.stderr is None:
        sys.stderr = open(os.devnull, "w", encoding="utf-8")


def run_headless_server(
    *,
    host: str = DEFAULT_DESKTOP_HOST,
    port: int = DEFAULT_DESKTOP_PORT,
    settings_file: str | Path | None = None,
    plugins_dir: str | Path | None = None,
    data_dir: str | Path | None = None,
    status_file: str | Path | None = None,
) -> int:
    _ensure_std_streams()
    paths = resolve_desktop_paths(
        settings_file=settings_file,
        plugins_dir=plugins_dir,
        data_dir=data_dir,
    )
    ensure_desktop_paths(paths)

    app_main.DEFAULT_SETTINGS_FILE = paths.settings_file
    app_main.DEFAULT_PLUGINS_DIR = paths.plugins_dir

    if settings_file is not None:
        os.environ["COVAS_SETTINGS_FILE"] = str(paths.settings_file)
    if plugins_dir is not None:
        os.environ["COVAS_PLUGINS_DIR"] = str(paths.plugins_dir)

    resolved_status = Path(status_file) if status_file is not None else None
    config = uvicorn.Config(
        app_main.app,
        host=host,
        port=port,
        log_config=None,
        log_level="info",
    )
    server = _NotifyingUvicornServer(
        config,
        status_file=resolved_status,
        settings_file=paths.settings_file,
        default_plugins_dir=paths.plugins_dir,
    )
    try:
        asyncio.run(server.serve())
    except SystemExit as exc:
        code = exc.code if isinstance(exc.code, int) else 1
        return code
    except KeyboardInterrupt:
        return 0
    except Exception as exc:
        if resolved_status is not None and server.startup_error is None:
            _atomic_write_json(
                resolved_status,
                _build_error_snapshot(
                    bind_host=host,
                    port=port,
                    settings_file=paths.settings_file,
                    plugins_dir=paths.plugins_dir,
                    error=str(exc),
                ),
            )
        return 1

    return 1 if server.startup_error else 0


def build_server_command(
    *,
    host: str,
    port: int,
    status_file: Path,
    settings_file: Path | None = None,
    plugins_dir: Path | None = None,
    data_dir: Path | None = None,
) -> list[str]:
    if getattr(sys, "frozen", False):
        cmd = [sys.executable, "--headless"]
    else:
        cmd = [sys.executable, "-m", "app.ui", "--headless"]

    cmd.extend(["--host", host, "--port", str(port), "--status-file", str(status_file)])
    if data_dir is not None:
        cmd.extend(["--data-dir", str(data_dir)])
    if settings_file is not None:
        cmd.extend(["--settings-file", str(settings_file)])
    if plugins_dir is not None:
        cmd.extend(["--plugins-dir", str(plugins_dir)])
    return cmd


class HostServerController:
    """Supervises the COVAS Plugin Host API server as a managed child process."""

    def __init__(
        self,
        *,
        host: str = DEFAULT_DESKTOP_HOST,
        port: int = DEFAULT_DESKTOP_PORT,
        settings_file: str | Path | None = None,
        plugins_dir: str | Path | None = None,
        data_dir: str | Path | None = None,
        on_change: Callable[[HostControllerState], None] | None = None,
        max_log_lines: int = 200,
    ) -> None:
        self._explicit_settings_file = Path(settings_file).expanduser() if settings_file is not None else None
        self._explicit_plugins_dir = Path(plugins_dir).expanduser() if plugins_dir is not None else None
        self._paths = resolve_desktop_paths(
            settings_file=settings_file,
            plugins_dir=plugins_dir,
            data_dir=data_dir,
        )
        self._host = host
        self._port = port
        self._on_change = on_change
        self._logs: deque[str] = deque(maxlen=max_log_lines)

        self._lock = threading.RLock()
        self._lifecycle_lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._generation = 0
        self._stopping_generation: int | None = None
        self._process: subprocess.Popen[str] | None = None
        self._temp_dir: tempfile.TemporaryDirectory[str] | None = None
        self._status_file: Path | None = None

        self._state = HostControllerState(
            state="stopped",
            bind_host=host,
            port=port,
            listening_url=format_listening_url(host, port),
            bind_address=f"{host}:{port}",
            settings_file=self._paths.settings_file,
            plugins_dir=self._paths.plugins_dir,
        )

    @property
    def paths(self) -> DesktopPaths:
        return self._paths

    def snapshot(self) -> HostControllerState:
        with self._lock:
            return HostControllerState(
                state=self._state.state,
                bind_host=self._state.bind_host,
                port=self._state.port,
                listening_url=self._state.listening_url,
                bind_address=self._state.bind_address,
                settings_file=self._state.settings_file,
                plugins_dir=self._state.plugins_dir,
                config=deepcopy(self._state.config),
                plugins=deepcopy(self._state.plugins),
                loaded_providers=deepcopy(self._state.loaded_providers),
                failed_plugins=deepcopy(self._state.failed_plugins),
                readiness=dict(self._state.readiness),
                error=self._state.error,
                logs=list(self._logs),
                pid=self._state.pid,
            )

    def _notify(self) -> None:
        with self._lock:
            self._cond.notify_all()
        if self._on_change is not None:
            try:
                self._on_change(self.snapshot())
            except Exception:
                pass

    def _apply_snapshot_dict(self, generation: int, payload: dict[str, Any]) -> bool:
        with self._lock:
            if generation != self._generation:
                return False
            self._state.state = str(payload.get("state") or "running")
            self._state.bind_host = str(payload.get("bind_host") or self._host)
            self._state.port = int(payload.get("port") or self._port)
            self._state.bind_address = str(
                payload.get("bind_address") or f"{self._state.bind_host}:{self._state.port}"
            )
            self._state.listening_url = str(
                payload.get("listening_url")
                or format_listening_url(self._state.bind_host, self._state.port)
            )
            if payload.get("settings_file"):
                self._state.settings_file = Path(str(payload["settings_file"]))
            if payload.get("plugins_dir"):
                self._state.plugins_dir = Path(str(payload["plugins_dir"]))
            config = payload.get("config")
            self._state.config = deepcopy(config) if isinstance(config, dict) else {}
            plugins = payload.get("plugins")
            self._state.plugins = deepcopy(plugins) if isinstance(plugins, list) else []
            loaded_providers = payload.get("loaded_providers")
            self._state.loaded_providers = (
                deepcopy(loaded_providers) if isinstance(loaded_providers, list) else []
            )
            failed_plugins = payload.get("failed_plugins")
            self._state.failed_plugins = (
                deepcopy(failed_plugins) if isinstance(failed_plugins, list) else []
            )
            readiness = payload.get("readiness")
            if isinstance(readiness, dict):
                self._state.readiness = {
                    "stt": bool(readiness.get("stt")),
                    "tts": bool(readiness.get("tts")),
                    "embedding": bool(readiness.get("embedding")),
                }
            raw_error = payload.get("error")
            self._state.error = str(raw_error) if raw_error else None
        self._notify()
        return True

    def _read_status_file(self, status_file: Path) -> dict[str, Any] | None:
        if not status_file.exists():
            return None
        try:
            data = json.loads(status_file.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        return data if isinstance(data, dict) else None

    def _read_output_loop(self, generation: int, proc: subprocess.Popen[str]) -> None:
        stream = proc.stdout
        if stream is None:
            return
        try:
            for raw_line in stream:
                line = raw_line.rstrip("\r\n")
                if not line:
                    continue
                with self._lock:
                    if generation != self._generation:
                        return
                    self._logs.append(line)
        except Exception:
            pass
        finally:
            try:
                stream.close()
            except Exception:
                pass

    def _watch_process(
        self,
        generation: int,
        proc: subprocess.Popen[str],
        status_file: Path,
    ) -> None:
        last_mtime_ns: int | None = None
        while True:
            with self._lock:
                if generation != self._generation:
                    return

            if status_file.exists():
                try:
                    mtime_ns = status_file.stat().st_mtime_ns
                except OSError:
                    mtime_ns = None
                if mtime_ns is not None and mtime_ns != last_mtime_ns:
                    payload = self._read_status_file(status_file)
                    if payload is not None:
                        last_mtime_ns = mtime_ns
                        self._apply_snapshot_dict(generation, payload)

            return_code = proc.poll()
            if return_code is not None:
                # Drain any final status file written right before exit.
                payload = self._read_status_file(status_file)
                if payload is not None and payload.get("state") == "error":
                    self._apply_snapshot_dict(generation, payload)
                    return

                with self._lock:
                    if generation != self._generation:
                        return
                    if self._stopping_generation == generation:
                        return
                    last_log = self._logs[-1] if self._logs else None
                    self._state.state = "error"
                    self._state.pid = None
                    self._state.error = (
                        last_log
                        or f"Host server exited unexpectedly (exit code {return_code})"
                    )
                self._notify()
                return

            time.sleep(0.05)

    def _cleanup_temp_dir(self, temp_dir: tempfile.TemporaryDirectory[str] | None) -> None:
        if temp_dir is None:
            return
        try:
            temp_dir.cleanup()
        except OSError:
            pass

    def _stop_unlocked(self, timeout: float, *, next_state: str) -> None:
        with self._lock:
            proc = self._process
            generation = self._generation
            temp_dir = self._temp_dir
            self._stopping_generation = generation
            self._process = None
            self._temp_dir = None
            self._status_file = None

        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                try:
                    proc.kill()
                    proc.wait(timeout=2.0)
                except Exception:
                    pass
            except Exception:
                pass

        self._cleanup_temp_dir(temp_dir)

        with self._lock:
            if generation == self._generation:
                self._state.state = next_state
                self._state.pid = None
                if next_state == "stopped":
                    self._state.error = None
        self._notify()

    def start(self) -> None:
        with self._lifecycle_lock:
            if self._process is not None and self._process.poll() is None:
                return
            self._start_unlocked()

    def _start_unlocked(self) -> None:
        ensure_desktop_paths(self._paths)

        temp_dir = tempfile.TemporaryDirectory(prefix="covas-plugin-host-")
        status_file = Path(temp_dir.name) / "status.json"

        cmd = build_server_command(
            host=self._host,
            port=self._port,
            status_file=status_file,
            settings_file=self._explicit_settings_file,
            plugins_dir=self._explicit_plugins_dir,
            data_dir=self._paths.data_dir,
        )

        env = os.environ.copy()
        env["PYTHONUNBUFFERED"] = "1"
        if self._explicit_settings_file is None and not env.get("COVAS_SETTINGS_FILE"):
            # Ensure settings file path matches desktop default when not overridden.
            pass

        popen_kwargs: dict[str, Any] = {
            "stdout": subprocess.PIPE,
            "stderr": subprocess.STDOUT,
            "text": True,
            "encoding": "utf-8",
            "errors": "replace",
            "bufsize": 1,
            "env": env,
        }
        if sys.platform == "win32":
            popen_kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        if not getattr(sys, "frozen", False):
            popen_kwargs["cwd"] = str(Path(__file__).resolve().parent.parent)

        with self._lock:
            self._generation += 1
            generation = self._generation
            self._stopping_generation = None
            self._logs.clear()
            self._state.state = "starting"
            self._state.error = None
            self._state.listening_url = format_listening_url(self._host, self._port)
            self._state.bind_host = self._host
            self._state.port = self._port
            self._state.bind_address = f"{self._host}:{self._port}"
            self._state.settings_file = self._paths.settings_file
            self._state.plugins_dir = self._paths.plugins_dir
            self._state.pid = None
            self._temp_dir = temp_dir
            self._status_file = status_file
        self._notify()

        try:
            proc = subprocess.Popen(cmd, **popen_kwargs)
        except Exception as exc:
            self._cleanup_temp_dir(temp_dir)
            with self._lock:
                if generation == self._generation:
                    self._temp_dir = None
                    self._status_file = None
                    self._state.state = "error"
                    self._state.error = f"Failed to start host process: {exc}"
            self._notify()
            return

        with self._lock:
            self._process = proc
            self._state.pid = proc.pid

        threading.Thread(
            target=self._read_output_loop,
            args=(generation, proc),
            name=f"host-output-{generation}",
            daemon=True,
        ).start()
        threading.Thread(
            target=self._watch_process,
            args=(generation, proc, status_file),
            name=f"host-watch-{generation}",
            daemon=True,
        ).start()

    def stop(self, timeout: float = 5.0) -> None:
        with self._lifecycle_lock:
            self._stop_unlocked(timeout=timeout, next_state="stopped")

    def restart(self, timeout: float = 5.0) -> None:
        with self._lifecycle_lock:
            self._stop_unlocked(timeout=timeout, next_state="restarting")
            self._start_unlocked()

    def wait_until_ready(self, timeout: float = 15.0) -> HostControllerState:
        deadline = time.monotonic() + timeout
        with self._lock:
            while self._state.state not in {"running", "degraded", "error"}:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                self._cond.wait(timeout=remaining)
        return self.snapshot()
