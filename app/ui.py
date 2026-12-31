from __future__ import annotations

import argparse
import json
import multiprocessing
import os
import signal
import sys
import threading
from pathlib import Path
from typing import Any, Sequence

from . import main as app_main
from .desktop import (
    DEFAULT_DESKTOP_HOST,
    DEFAULT_DESKTOP_PORT,
    HostControllerState,
    HostServerController,
    ensure_desktop_paths,
    open_folder,
    run_headless_server,
)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    default_host = os.getenv("COVAS_HOST") or DEFAULT_DESKTOP_HOST
    raw_port = os.getenv("COVAS_PORT")
    try:
        default_port = int(raw_port) if raw_port else DEFAULT_DESKTOP_PORT
    except ValueError:
        default_port = DEFAULT_DESKTOP_PORT

    parser = argparse.ArgumentParser(
        prog="covas-plugin-host",
        description="COVAS Plugin Host desktop launcher and optional UI",
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Run only the HTTP API server without opening the desktop UI",
    )
    parser.add_argument(
        "--host",
        default=default_host,
        help=f"Host interface to bind (default: {default_host})",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=default_port,
        help=f"Port to listen on (default: {default_port})",
    )
    parser.add_argument(
        "--data-dir",
        default=None,
        help="Base data directory for default settings.json and plugins/ folder",
    )
    parser.add_argument(
        "--settings-file",
        default=None,
        help="Path to settings.json (overrides COVAS_SETTINGS_FILE)",
    )
    parser.add_argument(
        "--plugins-dir",
        default=None,
        help="Path to plugins directory (overrides COVAS_PLUGINS_DIR)",
    )
    parser.add_argument(
        "--status-file",
        default=None,
        help=argparse.SUPPRESS,
    )
    return parser.parse_args(argv)


def format_applied_config_json(config: dict[str, Any]) -> str:
    return json.dumps(config, indent=2, ensure_ascii=False)


def format_plugin_rows(state: HostControllerState) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for plugin in state.plugins:
        name = str(plugin.get("name") or plugin.get("slug") or "Unknown")
        slug = str(plugin.get("slug") or "")
        display_name = f"{name} ({slug})" if slug and slug.lower() != name.lower() else name
        version = str(plugin.get("version") or "—")

        active_providers = plugin.get("active_providers") or []
        registered_providers = plugin.get("registered_providers") or []
        if active_providers:
            parts = [
                f"{p.get('kind', '?')}: {p.get('id', p.get('model', '?'))} (x{p.get('concurrency', 1)})"
                for p in active_providers
            ]
            providers_text = ", ".join(parts)
            status_text = "Loaded (Active)"
        elif registered_providers:
            parts = [
                f"{p.get('kind', '?')}: {p.get('id', '?')}"
                for p in registered_providers
            ]
            providers_text = f"Registered (not enabled): {', '.join(parts)}"
            status_text = "Loaded"
        else:
            providers_text = "No model providers"
            status_text = "Loaded"

        detail_parts = [f"GUID: {plugin.get('guid') or 'n/a'}"]
        if plugin.get("folder"):
            detail_parts.append(f"Folder: {plugin['folder']}")
        if plugin.get("author"):
            detail_parts.append(f"Author: {plugin['author']}")
        rows.append(
            {
                "plugin": display_name,
                "version": version,
                "providers": providers_text,
                "status": status_text,
                "tag": "loaded",
                "detail": "  |  ".join(detail_parts),
            }
        )

    for failed in state.failed_plugins:
        manifest = failed.get("manifest") if isinstance(failed.get("manifest"), dict) else None
        raw_file = str(failed.get("file") or "")
        folder_name = Path(raw_file).parent.name if raw_file else "Unknown"
        name = str((manifest or {}).get("name") or folder_name)
        version = str((manifest or {}).get("version") or "—")
        error_msg = str(failed.get("error") or "Failed to load")
        rows.append(
            {
                "plugin": name,
                "version": version,
                "providers": error_msg,
                "status": "Failed",
                "tag": "failed",
                "detail": f"Error in {raw_file or name}: {error_msg}",
            }
        )

    return rows


def _status_display(state: str) -> tuple[str, str]:
    mapping = {
        "running": ("Running", "#22c55e"),
        "degraded": ("Degraded", "#f59e0b"),
        "starting": ("Starting...", "#38bdf8"),
        "restarting": ("Restarting...", "#38bdf8"),
        "error": ("Error", "#ef4444"),
        "stopped": ("Stopped", "#64748b"),
    }
    return mapping.get(state, (state.capitalize(), "#94a3b8"))


def _monospace_font() -> tuple[str, int]:
    if sys.platform == "darwin":
        return ("Menlo", 11)
    if sys.platform == "win32":
        return ("Consolas", 10)
    return ("DejaVu Sans Mono", 10)


def _ui_font(size: int = 10, weight: str = "normal") -> tuple[str, int, str]:
    if sys.platform == "darwin":
        family = "Helvetica Neue"
    elif sys.platform == "win32":
        family = "Segoe UI"
    else:
        family = "DejaVu Sans"
    return (family, size, weight)


def run_ui(
    *,
    host: str = DEFAULT_DESKTOP_HOST,
    port: int = DEFAULT_DESKTOP_PORT,
    settings_file: str | Path | None = None,
    plugins_dir: str | Path | None = None,
    data_dir: str | Path | None = None,
) -> int:
    import tkinter as tk
    from tkinter import messagebox, ttk

    BG = "#0f141d"
    CARD = "#171e2b"
    SURFACE = "#0c1018"
    BORDER = "#283347"
    FG = "#e6edf7"
    MUTED = "#94a3b8"
    ACCENT = "#f59e0b"
    ACCENT_HOVER = "#fbbf24"
    ACCENT_FG = "#0f141d"
    BTN_BG = "#243044"
    BTN_HOVER = "#31415c"
    ERR_BG = "#3b171b"
    ERR_FG = "#fecaca"

    root = tk.Tk()
    root.title("COVAS Plugin Host")
    root.geometry("940x700")
    root.minsize(740, 540)
    root.configure(bg=BG)

    style = ttk.Style(root)
    try:
        style.theme_use("clam")
    except tk.TclError:
        pass

    style.configure("App.TFrame", background=BG)
    style.configure("Card.TFrame", background=CARD)
    style.configure("App.TLabel", background=BG, foreground=FG, font=_ui_font(10))
    style.configure("Card.TLabel", background=CARD, foreground=FG, font=_ui_font(10))
    style.configure("Muted.TLabel", background=CARD, foreground=MUTED, font=_ui_font(9))
    style.configure("AppMuted.TLabel", background=BG, foreground=MUTED, font=_ui_font(9))
    style.configure("Title.TLabel", background=BG, foreground=FG, font=_ui_font(15, "bold"))
    style.configure("Section.TLabel", background=CARD, foreground=FG, font=_ui_font(10, "bold"))

    style.configure(
        "Primary.TButton",
        background=ACCENT,
        foreground=ACCENT_FG,
        borderwidth=0,
        focusthickness=0,
        padding=(14, 7),
        font=_ui_font(10, "bold"),
    )
    style.map(
        "Primary.TButton",
        background=[("disabled", "#6b5526"), ("active", ACCENT_HOVER)],
        foreground=[("disabled", "#cbd5e1"), ("active", ACCENT_FG)],
    )

    style.configure(
        "Secondary.TButton",
        background=BTN_BG,
        foreground=FG,
        borderwidth=0,
        focusthickness=0,
        padding=(12, 7),
        font=_ui_font(10),
    )
    style.map(
        "Secondary.TButton",
        background=[("disabled", "#1c2433"), ("active", BTN_HOVER)],
        foreground=[("disabled", MUTED), ("active", FG)],
    )

    style.configure(
        "Small.TButton",
        background=BTN_BG,
        foreground=FG,
        borderwidth=0,
        focusthickness=0,
        padding=(10, 4),
        font=_ui_font(9),
    )
    style.map(
        "Small.TButton",
        background=[("disabled", "#1c2433"), ("active", BTN_HOVER)],
        foreground=[("disabled", MUTED), ("active", FG)],
    )

    style.configure(
        "Plugins.Treeview",
        background=SURFACE,
        fieldbackground=SURFACE,
        foreground=FG,
        borderwidth=0,
        rowheight=26,
        font=_ui_font(10),
    )
    style.configure(
        "Plugins.Treeview.Heading",
        background=BTN_BG,
        foreground=FG,
        borderwidth=0,
        font=_ui_font(9, "bold"),
    )
    style.map(
        "Plugins.Treeview",
        background=[("selected", "#263651")],
        foreground=[("selected", FG)],
    )
    style.map(
        "Plugins.Treeview.Heading",
        background=[("active", BTN_HOVER)],
    )

    pending_lock = threading.Lock()
    pending_state: dict[str, HostControllerState | None] = {"latest": None}
    current_state_ref: dict[str, HostControllerState | None] = {"value": None}
    row_details: dict[str, str] = {}
    closing = False
    signal_shutdown_requested = False

    def on_controller_change(new_state: HostControllerState) -> None:
        with pending_lock:
            pending_state["latest"] = new_state

    controller = HostServerController(
        host=host,
        port=port,
        settings_file=settings_file,
        plugins_dir=plugins_dir,
        data_dir=data_dir,
        on_change=on_controller_change,
    )

    # Outer container
    outer = ttk.Frame(root, style="App.TFrame", padding=16)
    outer.pack(fill="both", expand=True)

    # --- Header ---
    header = ttk.Frame(outer, style="App.TFrame")
    header.pack(fill="x", pady=(0, 12))

    title_box = ttk.Frame(header, style="App.TFrame")
    title_box.pack(side="left", fill="x", expand=True)
    ttk.Label(title_box, text="COVAS Plugin Host", style="Title.TLabel").pack(side="left")
    ttk.Label(
        title_box,
        text=f"v{app_main.app.version}",
        style="AppMuted.TLabel",
    ).pack(side="left", padx=(8, 0), pady=(4, 0))

    status_frame = ttk.Frame(header, style="App.TFrame")
    status_frame.pack(side="right")

    status_dot = tk.Canvas(
        status_frame, width=12, height=12, bg=BG, highlightthickness=0, bd=0
    )
    status_dot.pack(side="left", padx=(0, 6))
    dot_item = status_dot.create_oval(2, 2, 10, 10, fill="#64748b", outline="")

    status_var = tk.StringVar(value="Starting...")
    status_label = ttk.Label(
        status_frame,
        textvariable=status_var,
        style="App.TLabel",
        font=_ui_font(10, "bold"),
    )
    status_label.pack(side="left", padx=(0, 12))

    def handle_restart() -> None:
        restart_btn.configure(state="disabled", text="Restarting...")
        threading.Thread(target=controller.restart, name="ui-restart", daemon=True).start()

    restart_btn = ttk.Button(
        status_frame,
        text="Restart",
        style="Primary.TButton",
        command=handle_restart,
    )
    restart_btn.pack(side="left")

    # --- Connection & Folders Card ---
    top_card = tk.Frame(
        outer,
        bg=CARD,
        highlightbackground=BORDER,
        highlightthickness=1,
        padx=14,
        pady=12,
    )
    top_card.pack(fill="x", pady=(0, 12))

    url_row = ttk.Frame(top_card, style="Card.TFrame")
    url_row.pack(fill="x")

    ttk.Label(url_row, text="Listening API URL", style="Section.TLabel").pack(
        side="left", padx=(0, 10)
    )

    url_var = tk.StringVar(value=controller.snapshot().listening_url)
    url_entry = tk.Entry(
        url_row,
        textvariable=url_var,
        state="readonly",
        readonlybackground=SURFACE,
        fg=FG,
        insertbackground=FG,
        relief="flat",
        highlightbackground=BORDER,
        highlightcolor=ACCENT,
        highlightthickness=1,
        font=_monospace_font(),
    )
    url_entry.pack(side="left", fill="x", expand=True, ipady=4, padx=(0, 8))

    copy_url_after_id: list[str | None] = [None]

    def handle_copy_url() -> None:
        text = url_var.get().strip()
        if not text:
            return
        root.clipboard_clear()
        root.clipboard_append(text)
        copy_url_btn.configure(text="Copied")
        if copy_url_after_id[0] is not None:
            root.after_cancel(copy_url_after_id[0])
        copy_url_after_id[0] = root.after(1500, lambda: copy_url_btn.configure(text="Copy URL"))

    copy_url_btn = ttk.Button(
        url_row,
        text="Copy URL",
        style="Small.TButton",
        command=handle_copy_url,
    )
    copy_url_btn.pack(side="left")

    meta_row = ttk.Frame(top_card, style="Card.TFrame")
    meta_row.pack(fill="x", pady=(8, 0))

    bind_info_var = tk.StringVar(value="")
    ttk.Label(meta_row, textvariable=bind_info_var, style="Muted.TLabel").pack(side="left")

    readiness_var = tk.StringVar(value="STT: —   TTS: —   Embedding: —")
    ttk.Label(meta_row, textvariable=readiness_var, style="Muted.TLabel").pack(side="right")

    divider = tk.Frame(top_card, bg=BORDER, height=1)
    divider.pack(fill="x", pady=10)

    folders_row = ttk.Frame(top_card, style="Card.TFrame")
    folders_row.pack(fill="x")

    def handle_open_plugins_folder() -> None:
        state = current_state_ref["value"] or controller.snapshot()
        try:
            open_folder(state.plugins_dir)
        except Exception as exc:
            messagebox.showerror("Open Plugins Folder", f"Could not open plugins folder:\n{exc}")

    def handle_open_settings_folder() -> None:
        state = current_state_ref["value"] or controller.snapshot()
        try:
            ensure_desktop_paths(controller.paths)
            open_folder(state.settings_file.parent)
        except Exception as exc:
            messagebox.showerror("Open Settings Folder", f"Could not open settings folder:\n{exc}")

    ttk.Button(
        folders_row,
        text="Open Plugins Folder",
        style="Secondary.TButton",
        command=handle_open_plugins_folder,
    ).pack(side="left", padx=(0, 8))

    ttk.Button(
        folders_row,
        text="Open Settings Folder",
        style="Secondary.TButton",
        command=handle_open_settings_folder,
    ).pack(side="left")

    paths_info_frame = ttk.Frame(top_card, style="Card.TFrame")
    paths_info_frame.pack(fill="x", pady=(8, 0))

    plugins_path_var = tk.StringVar(value=f"Plugins: {controller.paths.plugins_dir}")
    settings_path_var = tk.StringVar(value=f"Settings: {controller.paths.settings_file}")
    ttk.Label(paths_info_frame, textvariable=plugins_path_var, style="Muted.TLabel").pack(
        anchor="w"
    )
    ttk.Label(paths_info_frame, textvariable=settings_path_var, style="Muted.TLabel").pack(
        anchor="w"
    )

    # --- Error Banner (hidden unless error) ---
    error_banner = tk.Frame(
        outer,
        bg=ERR_BG,
        highlightbackground="#7f1d1d",
        highlightthickness=1,
        padx=12,
        pady=8,
    )
    error_var = tk.StringVar(value="")
    error_label = tk.Label(
        error_banner,
        textvariable=error_var,
        bg=ERR_BG,
        fg=ERR_FG,
        anchor="w",
        justify="left",
        wraplength=860,
        font=_ui_font(9),
    )
    error_label.pack(fill="x")

    # --- Resizable Main Split: Plugins + Applied Config JSON ---
    paned = tk.PanedWindow(
        outer,
        orient="vertical",
        bg=BG,
        sashwidth=6,
        sashrelief="flat",
        bd=0,
    )
    paned.pack(fill="both", expand=True)

    # Top pane: Loaded Plugins
    plugins_card = tk.Frame(
        paned,
        bg=CARD,
        highlightbackground=BORDER,
        highlightthickness=1,
        padx=14,
        pady=12,
    )
    paned.add(plugins_card, minsize=180)

    plugins_header = ttk.Frame(plugins_card, style="Card.TFrame")
    plugins_header.pack(fill="x", pady=(0, 8))

    plugins_title_var = tk.StringVar(value="Loaded Plugins (0)")
    ttk.Label(plugins_header, textvariable=plugins_title_var, style="Section.TLabel").pack(
        side="left"
    )

    plugins_summary_var = tk.StringVar(value="")
    ttk.Label(plugins_header, textvariable=plugins_summary_var, style="Muted.TLabel").pack(
        side="right"
    )

    tree_container = ttk.Frame(plugins_card, style="Card.TFrame")
    tree_container.pack(fill="both", expand=True)

    columns = ("plugin", "version", "providers", "status")
    plugins_tree = ttk.Treeview(
        tree_container,
        columns=columns,
        show="headings",
        style="Plugins.Treeview",
        selectmode="browse",
    )
    plugins_tree.heading("plugin", text="Plugin", anchor="w")
    plugins_tree.heading("version", text="Version", anchor="w")
    plugins_tree.heading("providers", text="Providers / Details", anchor="w")
    plugins_tree.heading("status", text="Status", anchor="w")

    plugins_tree.column("plugin", width=220, minwidth=140, stretch=False)
    plugins_tree.column("version", width=80, minwidth=60, stretch=False)
    plugins_tree.column("providers", width=420, minwidth=180, stretch=True)
    plugins_tree.column("status", width=115, minwidth=85, stretch=False)

    plugins_tree.tag_configure("loaded", foreground=FG)
    plugins_tree.tag_configure("failed", foreground="#fca5a5")
    plugins_tree.tag_configure("empty", foreground=MUTED)

    tree_yscroll = ttk.Scrollbar(tree_container, orient="vertical", command=plugins_tree.yview)
    plugins_tree.configure(yscrollcommand=tree_yscroll.set)
    plugins_tree.pack(side="left", fill="both", expand=True)
    tree_yscroll.pack(side="right", fill="y")

    plugin_detail_var = tk.StringVar(value="")
    ttk.Label(
        plugins_card,
        textvariable=plugin_detail_var,
        style="Muted.TLabel",
    ).pack(fill="x", pady=(6, 0))

    def on_plugin_select(_event: Any) -> None:
        selected = plugins_tree.selection()
        if not selected:
            plugin_detail_var.set("")
            return
        plugin_detail_var.set(row_details.get(selected[0], ""))

    plugins_tree.bind("<<TreeviewSelect>>", on_plugin_select)

    # Bottom pane: Applied Config (Read-Only JSON)
    config_card = tk.Frame(
        paned,
        bg=CARD,
        highlightbackground=BORDER,
        highlightthickness=1,
        padx=14,
        pady=12,
    )
    paned.add(config_card, minsize=180)

    config_header = ttk.Frame(config_card, style="Card.TFrame")
    config_header.pack(fill="x", pady=(0, 8))

    ttk.Label(
        config_header,
        text="Applied Config (Read-Only JSON)",
        style="Section.TLabel",
    ).pack(side="left")

    copy_json_after_id: list[str | None] = [None]

    def handle_copy_json() -> None:
        text = config_text.get("1.0", "end-1c")
        if not text:
            return
        root.clipboard_clear()
        root.clipboard_append(text)
        copy_json_btn.configure(text="Copied")
        if copy_json_after_id[0] is not None:
            root.after_cancel(copy_json_after_id[0])
        copy_json_after_id[0] = root.after(
            1500, lambda: copy_json_btn.configure(text="Copy JSON")
        )

    copy_json_btn = ttk.Button(
        config_header,
        text="Copy JSON",
        style="Small.TButton",
        command=handle_copy_json,
    )
    copy_json_btn.pack(side="right")

    config_container = ttk.Frame(config_card, style="Card.TFrame")
    config_container.pack(fill="both", expand=True)

    config_text = tk.Text(
        config_container,
        bg=SURFACE,
        fg=FG,
        insertbackground=FG,
        selectbackground="#263651",
        selectforeground=FG,
        relief="flat",
        highlightbackground=BORDER,
        highlightthickness=1,
        font=_monospace_font(),
        wrap="none",
        state="disabled",
        padx=10,
        pady=8,
    )
    config_yscroll = ttk.Scrollbar(config_container, orient="vertical", command=config_text.yview)
    config_xscroll = ttk.Scrollbar(config_container, orient="horizontal", command=config_text.xview)
    config_text.configure(
        yscrollcommand=config_yscroll.set,
        xscrollcommand=config_xscroll.set,
    )
    config_text.grid(row=0, column=0, sticky="nsew")
    config_yscroll.grid(row=0, column=1, sticky="ns")
    config_xscroll.grid(row=1, column=0, sticky="ew")
    config_container.rowconfigure(0, weight=1)
    config_container.columnconfigure(0, weight=1)

    # Allow clicking into the disabled Text widget to focus and copy with Ctrl+C / Cmd+C.
    config_text.bind("<Button-1>", lambda _e: config_text.focus_set())

    def render_state(state: HostControllerState) -> None:
        current_state_ref["value"] = state
        label_text, dot_color = _status_display(state.state)
        status_var.set(label_text)
        status_dot.itemconfigure(dot_item, fill=dot_color)

        is_busy = state.state in {"starting", "restarting"}
        restart_btn.configure(
            state="disabled" if is_busy else "normal",
            text="Restarting..." if state.state == "restarting" else "Restart",
        )

        url_var.set(state.listening_url)
        if state.bind_host in {"0.0.0.0", "::"}:
            bind_info_var.set(f"Bound to {state.bind_address}")
        else:
            bind_info_var.set(f"Host: {state.bind_address}")

        r = state.readiness
        readiness_var.set(
            f"STT: {'Ready' if r.get('stt') else '—'}   "
            f"TTS: {'Ready' if r.get('tts') else '—'}   "
            f"Embedding: {'Ready' if r.get('embedding') else '—'}"
        )

        plugins_path_var.set(f"Plugins: {state.plugins_dir}")
        settings_path_var.set(f"Settings: {state.settings_file}")

        if state.error:
            error_var.set(state.error)
            if not error_banner.winfo_ismapped():
                error_banner.pack(fill="x", pady=(0, 12), before=paned)
        else:
            if error_banner.winfo_ismapped():
                error_banner.pack_forget()

        # Update plugins table
        for item_id in plugins_tree.get_children():
            plugins_tree.delete(item_id)
        row_details.clear()

        loaded_count = len(state.plugins)
        failed_count = len(state.failed_plugins)
        active_provider_count = len(state.loaded_providers)
        plugins_title_var.set(f"Loaded Plugins ({loaded_count})")
        summary_parts = [f"{active_provider_count} active provider(s)"]
        if failed_count:
            summary_parts.append(f"{failed_count} failed")
        plugins_summary_var.set("  •  ".join(summary_parts))

        rows = format_plugin_rows(state)
        if not rows:
            hint = (
                "Starting plugin host..."
                if is_busy
                else "No plugins loaded. Open Plugins Folder, extract plugins into subfolders, update settings.json, and click Restart."
            )
            plugins_tree.insert("", "end", values=("(none)", "—", hint, "—"), tags=("empty",))
            plugin_detail_var.set("")
        else:
            for row in rows:
                iid = plugins_tree.insert(
                    "",
                    "end",
                    values=(row["plugin"], row["version"], row["providers"], row["status"]),
                    tags=(row["tag"],),
                )
                row_details[iid] = row["detail"]
            plugin_detail_var.set("Select a plugin row to inspect its GUID, path, or load error.")

        # Update read-only JSON view
        formatted_json = format_applied_config_json(state.config) if state.config else "{}"
        config_text.configure(state="normal")
        config_text.delete("1.0", "end")
        config_text.insert("1.0", formatted_json)
        config_text.configure(state="disabled")

    def poll_updates() -> None:
        if closing:
            return
        if signal_shutdown_requested:
            shutdown()
            return
        with pending_lock:
            latest = pending_state["latest"]
            pending_state["latest"] = None
        if latest is not None:
            render_state(latest)
        root.after(80, poll_updates)

    def shutdown() -> None:
        nonlocal closing
        if closing:
            return
        closing = True
        status_var.set("Stopping...")
        restart_btn.configure(state="disabled")
        root.update_idletasks()
        try:
            controller.stop()
        finally:
            root.destroy()

    root.protocol("WM_DELETE_WINDOW", shutdown)

    def _handle_signal(_signum: int, _frame: Any) -> None:
        nonlocal signal_shutdown_requested
        signal_shutdown_requested = True

    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            signal.signal(sig, _handle_signal)
        except (ValueError, OSError):
            pass

    render_state(controller.snapshot())
    root.after(80, poll_updates)
    threading.Thread(target=controller.start, name="ui-initial-start", daemon=True).start()

    try:
        root.mainloop()
    finally:
        controller.stop()

    return 0


def main(argv: Sequence[str] | None = None) -> int:
    multiprocessing.freeze_support()
    args = parse_args(argv)
    if args.headless:
        return run_headless_server(
            host=args.host,
            port=args.port,
            settings_file=args.settings_file,
            plugins_dir=args.plugins_dir,
            data_dir=args.data_dir,
            status_file=args.status_file,
        )
    return run_ui(
        host=args.host,
        port=args.port,
        settings_file=args.settings_file,
        plugins_dir=args.plugins_dir,
        data_dir=args.data_dir,
    )


if __name__ == "__main__":
    raise SystemExit(main())
