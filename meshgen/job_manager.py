"""Non-blocking subprocess job manager bridged safely into Blender via bpy.app.timers."""

from __future__ import annotations

import json
import os
import queue
import subprocess
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional

import bpy

from .constants import EVENT_PREFIX

POLL_INTERVAL_SEC = 0.15


@dataclass
class ActiveJob:
    """Represents a running background worker subprocess."""

    kind: str
    label: str
    command: List[str]
    log_path: Path
    env: Dict[str, str] = field(default_factory=dict)
    on_complete: Optional[Callable[[bool, Dict, str], None]] = None
    process: Optional[subprocess.Popen] = None
    event_queue: queue.Queue = field(default_factory=queue.Queue)
    reader_thread: Optional[threading.Thread] = None
    cancelled: bool = False
    started_at: float = field(default_factory=time.time)
    last_result_payload: Dict = field(default_factory=dict)
    last_error_message: str = ""
    recent_lines: List[str] = field(default_factory=list)


class MeshGenJobManager:
    """Coordinates a single active heavy AI / download / setup subprocess."""

    def __init__(self) -> None:
        self._job: Optional[ActiveJob] = None
        self._timer_registered: bool = False

    @property
    def is_busy(self) -> bool:
        return self._job is not None

    @property
    def current_job(self) -> Optional[ActiveJob]:
        return self._job

    def start_job(
        self,
        *,
        kind: str,
        label: str,
        command: List[str],
        log_path: Path,
        env_overrides: Optional[Dict[str, str]] = None,
        on_complete: Optional[Callable[[bool, Dict, str], None]] = None,
    ) -> tuple[bool, str]:
        if self._job is not None:
            return False, f"Another task is already running: {self._job.label}"

        log_path.parent.mkdir(parents=True, exist_ok=True)
        env = os.environ.copy()
        env["PYTHONUNBUFFERED"] = "1"
        env["PYTHONIOENCODING"] = "utf-8"
        if env_overrides:
            env.update(env_overrides)

        job = ActiveJob(
            kind=kind,
            label=label,
            command=command,
            log_path=log_path,
            env=env,
            on_complete=on_complete,
        )

        popen_kwargs: Dict = {
            "stdout": subprocess.PIPE,
            "stderr": subprocess.STDOUT,
            "text": True,
            "encoding": "utf-8",
            "errors": "replace",
            "bufsize": 1,
            "env": env,
        }
        if os.name == "nt":
            popen_kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)

        try:
            job.process = subprocess.Popen(command, **popen_kwargs)
        except Exception as exc:
            return False, f"Failed to launch worker process: {exc}"

        self._job = job
        self._update_scene_state(
            is_busy=True,
            job_kind=kind,
            job_label=label,
            progress=1.0,
            status=f"Starting {label}...",
            last_error="",
        )

        thread = threading.Thread(target=self._stream_reader, args=(job,), daemon=True)
        job.reader_thread = thread
        thread.start()

        if not self._timer_registered:
            self._timer_registered = True
            bpy.app.timers.register(self._poll_timer, first_interval=POLL_INTERVAL_SEC, persistent=True)

        self._tag_redraw()
        return True, "Started"

    def cancel_job(self) -> bool:
        job = self._job
        if job is None:
            return False
        job.cancelled = True
        proc = job.process
        if proc is not None and proc.poll() is None:
            try:
                if os.name == "nt":
                    subprocess.run(
                        ["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000),
                        timeout=5,
                    )
                else:
                    proc.terminate()
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass
        self._update_scene_state(status="Cancelling...")
        self._tag_redraw()
        return True

    def shutdown(self) -> None:
        if self._job is not None:
            self.cancel_job()
        if self._timer_registered:
            try:
                if bpy.app.timers.is_registered(self._poll_timer):
                    bpy.app.timers.unregister(self._poll_timer)
            except Exception:
                pass
            self._timer_registered = False

    def _stream_reader(self, job: ActiveJob) -> None:
        proc = job.process
        if proc is None or proc.stdout is None:
            return
        try:
            with open(job.log_path, "w", encoding="utf-8", errors="replace") as log_file:
                log_file.write(f"=== MeshGen Job: {job.label} ({job.kind}) ===\n")
                log_file.write(f"Command: {' '.join(job.command)}\n\n")
                log_file.flush()

                for raw_line in proc.stdout:
                    line = raw_line.rstrip("\r\n")
                    log_file.write(line + "\n")
                    log_file.flush()

                    if line.startswith(EVENT_PREFIX):
                        payload_str = line[len(EVENT_PREFIX) :].strip()
                        try:
                            payload = json.loads(payload_str)
                            job.event_queue.put(("event", payload))
                            continue
                        except json.JSONDecodeError:
                            pass

                    if line:
                        job.event_queue.put(("line", line))
        except Exception as exc:
            job.event_queue.put(("line", f"[reader error] {exc}"))
        finally:
            rc = proc.wait()
            job.event_queue.put(("exit", rc))

    def _poll_timer(self) -> Optional[float]:
        job = self._job
        if job is None:
            self._timer_registered = False
            return None

        finished = False
        exit_code = 0
        state_changed = False

        while True:
            try:
                kind, data = job.event_queue.get_nowait()
            except queue.Empty:
                break

            state_changed = True
            if kind == "event" and isinstance(data, dict):
                ev_type = data.get("type", "")
                if ev_type == "progress":
                    pct = float(data.get("percent", 0.0))
                    msg = str(data.get("message", ""))
                    self._update_scene_state(progress=max(0.0, min(100.0, pct)), status=msg)
                elif ev_type == "result":
                    job.last_result_payload = data
                elif ev_type == "error":
                    job.last_error_message = str(data.get("message", "Unknown worker error"))
            elif kind == "line" and isinstance(data, str):
                job.recent_lines.append(data)
                if len(job.recent_lines) > 40:
                    job.recent_lines.pop(0)
            elif kind == "exit":
                finished = True
                exit_code = int(data)

        if finished:
            self._job = None
            self._timer_registered = False

            if job.cancelled:
                self._update_scene_state(
                    is_busy=False,
                    job_kind="",
                    job_label="",
                    progress=0.0,
                    status="Cancelled",
                    last_error="",
                )
                if job.on_complete is not None:
                    try:
                        job.on_complete(False, {}, "Cancelled by user")
                    except Exception:
                        pass
            elif exit_code == 0:
                self._update_scene_state(
                    is_busy=False,
                    job_kind="",
                    job_label="",
                    progress=100.0,
                    status=f"{job.label} complete",
                    last_error="",
                )
                if job.on_complete is not None:
                    try:
                        job.on_complete(True, job.last_result_payload, "")
                    except Exception as exc:
                        self._update_scene_state(last_error=f"Post-process error: {exc}")
            else:
                err_msg = job.last_error_message
                if not err_msg and job.recent_lines:
                    err_msg = job.recent_lines[-1]
                if not err_msg:
                    err_msg = f"Worker exited with code {exit_code}. Check View Log for details."
                self._update_scene_state(
                    is_busy=False,
                    job_kind="",
                    job_label="",
                    progress=0.0,
                    status="Failed",
                    last_error=err_msg[:300],
                )
                if job.on_complete is not None:
                    try:
                        job.on_complete(False, job.last_result_payload, err_msg)
                    except Exception:
                        pass

            self._tag_redraw()
            return None

        if state_changed:
            self._tag_redraw()

        return POLL_INTERVAL_SEC

    @staticmethod
    def _update_scene_state(
        *,
        is_busy: Optional[bool] = None,
        job_kind: Optional[str] = None,
        job_label: Optional[str] = None,
        progress: Optional[float] = None,
        status: Optional[str] = None,
        last_error: Optional[str] = None,
    ) -> None:
        scene = getattr(bpy.context, "scene", None)
        if scene is None or not hasattr(scene, "meshgen"):
            return
        mg = scene.meshgen
        if is_busy is not None:
            mg.is_busy = is_busy
        if job_kind is not None:
            mg.active_job_kind = job_kind
        if job_label is not None:
            mg.active_job_label = job_label
        if progress is not None:
            mg.progress = progress
        if status is not None:
            mg.status_message = status
        if last_error is not None:
            mg.last_error = last_error

    @staticmethod
    def _tag_redraw() -> None:
        wm = getattr(bpy.context, "window_manager", None)
        if wm is None:
            return
        for window in wm.windows:
            screen = window.screen
            if screen is None:
                continue
            for area in screen.areas:
                if area.type in ("VIEW_3D", "PREFERENCES"):
                    area.tag_redraw()


JOB_MANAGER = MeshGenJobManager()
