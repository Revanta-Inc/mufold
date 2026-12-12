"""Rich and plain-text progress controllers for MuFold CLI commands."""

from collections.abc import Sequence
from threading import Event, Lock, Thread
from time import perf_counter
from typing import Any

from rich.console import Console
from rich.progress import (
    BarColumn,
    Progress,
    ProgressColumn,
    Task,
    TaskID,
    TextColumn,
    TimeElapsedColumn,
    TimeRemainingColumn,
)
from rich.table import Column
from rich.text import Text
from tensorferry import DownloadProgress, Pending

from mufold.progress import ProgressObserver, step_callbacks_enabled

_STAGES: tuple[tuple[str, str], ...] = (
    ("trunk", "    ├─ trunk"),
    ("diffusion", "    ├─ diffusion"),
    ("confidence", "    └─ confidence"),
)
# Job progress events name stages as the API does; their counts are in the units the API documents.
_REMOTE_STAGES = {"embedding": "esmc"}
_REMOTE_UNITS = {"trunk": "passes", "diffusion": "steps", "confidence": "samples"}
_JOB_STYLES = {"succeeded": "green", "failed": "red", "canceled": "yellow"}


_BYTE_UNITS = ("B", "KiB", "MiB", "GiB", "TiB")
# Wide enough for the longest detail, "downloading 786 KiB / 1.2 MiB"; a fixed width keeps the time column in place.
_STATUS_WIDTH = 30


def format_bytes(nbytes: int) -> str:
    """``nbytes`` with a three-character value, right-aligned so it keeps its width: ``1.2 MiB``, `` 12 MiB``.

    A unit is kept while its value fits in three digits, so 123 MiB reads ``123 MiB`` and 1000 MiB ``1.0 GiB``.
    """
    value, unit = float(nbytes), _BYTE_UNITS[0]
    for unit in _BYTE_UNITS:
        if round(value) < 1000 or unit == _BYTE_UNITS[-1]:
            break
        value /= 1024
    text = f"{value:.1f}" if unit != "B" and round(value, 1) < 10 else f"{value:.0f}"
    return f"{text:>3} {unit}"


class _StatusColumn(ProgressColumn):
    def __init__(self) -> None:
        super().__init__(table_column=Column(width=_STATUS_WIDTH, no_wrap=True, overflow="ellipsis"))

    def render(self, task: Task) -> Text:
        return Text(str(task.fields.get("detail", "")), style=str(task.fields.get("detail_style", "dim")))


class _TimeColumn(ProgressColumn):
    def __init__(self) -> None:
        super().__init__()
        self._elapsed = TimeElapsedColumn()
        self._remaining = TimeRemainingColumn(elapsed_when_finished=True)

    def render(self, task: Task) -> Text:
        if task.fields.get("show_eta"):
            return self._remaining.render(task)
        return self._elapsed.render(task)


class RichProgress(ProgressObserver):
    """Progress controller: live ``rich`` bars on TTY, plain logs off-TTY, silent when disabled.

    With ``remote``, the job runs on the Mu API: Job and Download rows replace Weights and Compile, and the job's
    progress events drive the same Predict rows as a local run.
    """

    def __init__(
        self, console: Console, *, header: str, live: bool = True, quiet: bool = False, remote: bool = False
    ) -> None:
        self._console = console
        self._header = header
        self._live = live and not quiet
        self._quiet = quiet
        self._remote = remote
        self._remote_done: set[str] = set()
        self._downloaded = (0, 0)
        self._downloaded_bytes = 0
        self._lock = Lock()
        self._stop = Event()
        self._poller: Thread | None = None
        self._compile_started = 0.0
        self._compile_active = self._compile_done = 0
        self._compile_finished = False
        self._stage_started: dict[str, float] = {}
        self._stage_units: dict[str, str] = {}
        self._completed_stages: set[str] = set()

        self._progress = Progress(
            TextColumn("{task.description:<18}", markup=False),
            BarColumn(bar_width=34),
            _StatusColumn(),
            _TimeColumn(),
            console=console,
            disable=not self._live,
            refresh_per_second=12,
            redirect_stdout=False,
            redirect_stderr=False,
        )
        self._weights_id: TaskID = self._progress.add_task(
            "  Weights", total=None, detail="starting", detail_style="cyan", visible=not remote
        )
        self._msa_id: TaskID = self._progress.add_task("  MSA", total=None, detail="pending", detail_style="dim")
        self._job_id: TaskID = self._progress.add_task(
            "  Job", total=1, completed=0, start=False, detail="pending", detail_style="dim", visible=remote
        )
        self._compile_id: TaskID = self._progress.add_task(
            "  Compile", total=1, completed=0, start=False, detail="pending", detail_style="dim", visible=not remote
        )
        self._predict_id: TaskID = self._progress.add_task(
            "  Predict", total=len(_STAGES), completed=0, start=False, detail="pending", detail_style="dim"
        )
        self._stage_ids: dict[str, TaskID] = {
            name: self._progress.add_task(
                label, total=1, completed=0, start=False, detail="pending", detail_style="dim", show_eta=True
            )
            for name, label in _STAGES
        }
        self._download_id: TaskID = self._progress.add_task(
            "  Download", total=1, completed=0, start=False, detail="pending", detail_style="dim", visible=remote
        )

    def __enter__(self) -> "RichProgress":
        if not self._quiet:
            self._console.print(self._header, style="bold" if self._live else None, highlight=False, markup=False)
        if self._live:
            self._progress.start()
        return self

    def __exit__(self, *_: object) -> None:
        self.stop_weights()
        if self._live:
            self._progress.stop()

    def _log(self, tag: str, message: str) -> None:
        if not self._quiet and not self._live:
            with self._lock:
                self._console.print(f"[{tag}] {message}", highlight=False, markup=False)

    def note(self, message: str) -> None:
        """Print a line above the bars, unless quiet."""
        if not self._quiet:
            self._console.print(message, highlight=False)

    def _update_bar(
        self,
        task_id: TaskID,
        *,
        completed: int | float | None = None,
        total: int | float | None = None,
        cap: float = 1.0,
        detail: str,
        detail_style: str = "cyan",
    ) -> None:
        """Update a bar monotonically using the Rich task's own ``completed / total`` state."""
        task = self._progress.tasks[task_id]
        prev_frac = min(task.completed / task.total, 1.0) if task.total else 0.0
        if total is not None and total > 0:
            raw = 0.0 if completed is None else min(max(completed, 0.0) / total, cap)
            self._progress.update(
                task_id, total=total, completed=max(prev_frac, raw) * total, detail=detail, detail_style=detail_style
            )
        elif prev_frac > 0.0:
            self._progress.update(task_id, detail=detail, detail_style=detail_style)
        else:
            self._progress.update(task_id, total=None, detail=detail, detail_style=detail_style)

    def track_weights(self, pendings: Sequence[Pending[Any]], downloads: DownloadProgress) -> None:
        if self._quiet:
            return
        started = perf_counter()
        self._log("weights", "loading...")

        def poll() -> None:
            while True:
                received, remote_total = downloads.snapshot()
                if any(p.done() and p.exception() is not None for p in pendings):
                    if self._live:
                        with self._lock:
                            self._progress.update(self._weights_id, detail="failed", detail_style="red")
                    return
                all_done = all(p.done() for p in pendings)
                if self._live:
                    self._update_weights_bar(
                        pendings, received, remote_total, max(perf_counter() - started, 1e-6), all_done
                    )
                elif all_done:
                    summary = f"loaded {format_bytes(received)}" if received > 0 else "ready"
                    self._log("weights", f"{summary} ({perf_counter() - started:.1f}s)")
                if all_done or self._stop.wait(0.1 if self._live else 0.2):
                    return

        self._poller = Thread(target=poll, name="mufold-weights-progress", daemon=True)
        self._poller.start()

    def _update_weights_bar(
        self, pendings: Sequence[Pending[Any]], received: int, remote_total: int | None, elapsed: float, done: bool
    ) -> None:
        totals = [p.progress[1] for p in pendings]
        local_done = sum(p.progress[0] for p in pendings)
        local_total = sum(t for t in totals if t is not None) if all(t is not None for t in totals) else 0
        with self._lock:
            if done:
                if received > 0:
                    total = max(received, remote_total or received)
                    detail = f"{format_bytes(received)} loaded"
                elif local_total > 0:
                    total = max(local_total, local_done)
                    detail = f"{format_bytes(total)} cached"
                else:
                    total, detail = 1, "cached"
                self._progress.update(
                    self._weights_id, total=total, completed=total, detail=detail, detail_style="green"
                )
                self._progress.stop_task(self._weights_id)
            elif remote_total:
                shown_total = max(remote_total, received)
                rate = f"{format_bytes(int(received / elapsed))}/s"
                self._update_bar(
                    self._weights_id,
                    completed=received,
                    total=shown_total,
                    cap=0.99,
                    detail=f"{format_bytes(received)} / {format_bytes(shown_total)}  {rate}",
                )
            elif received > 0:
                rate = f"{format_bytes(int(received / elapsed))}/s"
                self._update_bar(self._weights_id, detail=f"{format_bytes(received)}  {rate}")
            elif local_total > 0:
                shown_total = max(local_total, local_done)
                self._update_bar(
                    self._weights_id,
                    completed=local_done,
                    total=shown_total,
                    cap=0.99,
                    detail=f"{format_bytes(local_done)} / {format_bytes(shown_total)} (local)",
                )

    def stop_weights(self) -> None:
        self._stop.set()
        if self._poller is not None:
            self._poller.join(timeout=1.0)
            self._poller = None

    def on_msa_status(self, status: str, *, detail: str = "") -> None:
        text = f"{status} ({detail})" if detail else status
        self._log("msa", text)
        if self._live:
            with self._lock:
                self._update_bar(self._msa_id, detail=text)

    def on_msa_download(self, received: int, total: int | None) -> None:
        if not self._live:
            return
        has_total = total is not None and total > 0
        shown_total = max(total, received) if has_total and total else None
        detail = (
            f"downloading {format_bytes(received)} / {format_bytes(shown_total)}"
            if shown_total
            else f"downloading {format_bytes(received)}"
        )
        with self._lock:
            self._update_bar(self._msa_id, completed=received, total=shown_total, detail=detail)

    def on_msa_complete(self, num_sequences: int | None = None, *, cached: bool = False, skipped: bool = False) -> None:
        if skipped:
            detail, style = "skipped", "dim"
        else:
            label = "cached" if cached else "complete"
            detail, style = (f"{label} ({num_sequences} seqs)" if num_sequences is not None else label), "green"
        self._log("msa", detail)
        if self._live:
            with self._lock:
                self._progress.update(self._msa_id, total=1, completed=1, detail=detail, detail_style=style)
                # A remote run goes on to upload what it searched; on_msa_ready ends the row.
                if skipped or not self._remote:
                    self._progress.stop_task(self._msa_id)

    def on_msa_lookup(self, done: int, total: int) -> None:
        """Remote runs: ``done`` of ``total`` MSAs looked up in the organization's files."""
        if self._live:
            with self._lock:
                self._progress.update(self._msa_id, detail=f"looking up {done}/{total}", detail_style="cyan")

    def on_msa_upload(self, done: int, total: int) -> None:
        """Remote runs: ``done`` of ``total`` searched MSAs uploaded to the organization's files."""
        if self._live:
            with self._lock:
                self._progress.update(
                    self._msa_id, total=total, completed=done, detail=f"uploading {done}/{total}", detail_style="cyan"
                )

    def on_msa_ready(self, found: int, uploaded: int) -> None:
        """Remote runs: every MSA is in the organization's files, ``found`` there and ``uploaded``."""
        parts = (f"{found} found" if found else "", f"{uploaded} uploaded" if uploaded else "")
        detail = " · ".join(part for part in parts if part)
        self._log("msa", detail)
        if self._live:
            with self._lock:
                self._progress.update(self._msa_id, total=1, completed=1, detail=detail, detail_style="green")
                self._progress.stop_task(self._msa_id)

    def on_job_status(self, status: str) -> None:
        """Remote runs: the job's status."""
        self._log("job", status)
        if not self._live:
            return
        with self._lock:
            self._progress.start_task(self._job_id)
            if status in _JOB_STYLES:
                self._progress.update(
                    self._job_id, total=1, completed=1, detail=status, detail_style=_JOB_STYLES[status]
                )
                self._progress.stop_task(self._job_id)
            else:
                self._progress.update(self._job_id, total=None, detail=status, detail_style="cyan")

    def on_prediction_progress(self, stage: str, completed: float, total: int) -> None:
        """Remote runs: show a job's progress event as the stage events a local run reports."""
        stage = _REMOTE_STAGES.get(stage, stage)
        if stage not in self._stage_started:
            self.on_stage_start(stage, total=total, unit=_REMOTE_UNITS.get(stage, ""))
        if completed >= total and stage not in self._remote_done:
            self._remote_done.add(stage)
            self.on_stage_done(stage)
        elif 0 < completed < total:
            self.on_stage_step(stage, completed, total)

    def on_download(self, done: int, total: int) -> None:
        """Remote runs: ``done`` of ``total`` result files downloaded."""
        finished = done == total
        with self._lock:
            self._downloaded = (done, total)
            detail = self._download_detail()
            if self._live:
                self._progress.start_task(self._download_id)
                style = "green" if finished else "cyan"
                self._progress.update(self._download_id, total=total, completed=done, detail=detail, detail_style=style)
                if finished:
                    self._progress.stop_task(self._download_id)
        if finished:
            self._log("download", detail)

    def on_download_bytes(self, nbytes: int) -> None:
        """Remote runs: ``nbytes`` more of the result files arrived; called from the download threads."""
        with self._lock:
            self._downloaded_bytes += nbytes
            if self._live:
                self._progress.update(self._download_id, detail=self._download_detail())

    def _download_detail(self) -> str:
        done, total = self._downloaded
        return f"{done}/{total} · {format_bytes(self._downloaded_bytes)}"

    def on_compile_start(self, stage_names: Sequence[str], *, cached: bool = False, lazy: bool = False) -> None:
        with self._lock:
            if cached and self._compile_finished:
                return
            self._compile_started = perf_counter()
            self._compile_active = self._compile_done = 0
            if cached:
                self._compile_finished = True
            if self._live:
                self._progress.start_task(self._compile_id)
                if cached:
                    self._progress.update(self._compile_id, total=1, completed=1, detail="cached", detail_style="green")
                    self._progress.stop_task(self._compile_id)
                else:
                    total = max(len(stage_names), 1)
                    self._progress.update(
                        self._compile_id, total=total, completed=0, detail=f"0/{total}", detail_style="cyan"
                    )
        self._log("compile", "cached" if cached else ("preparing..." if lazy else "compiling..."))

    def on_compile_stage_start(self, index: int, name: str) -> None:
        with self._lock:
            self._compile_active += 1
            if self._live:
                prev_total = int(self._progress.tasks[self._compile_id].total or 1)
                total = max(prev_total, self._compile_active, self._compile_done, 1)
                self._update_bar(
                    self._compile_id,
                    completed=self._compile_done,
                    total=total,
                    detail=f"{self._compile_done}/{total} · {name}",
                )

    def on_compile_stage_done(self, index: int, name: str, seconds: float) -> None:
        with self._lock:
            self._compile_done += 1
            if self._live:
                prev_total = int(self._progress.tasks[self._compile_id].total or 1)
                total = max(prev_total, self._compile_active, self._compile_done, 1)
                self._update_bar(
                    self._compile_id,
                    completed=self._compile_done,
                    total=total,
                    detail=f"{self._compile_done}/{total}",
                )

    def on_compile_done(self, *, cached: bool = False) -> None:
        if cached:
            return
        with self._lock:
            self._compile_finished = True
            prev_total = int(self._progress.tasks[self._compile_id].total or 1)
            total = max(prev_total, self._compile_active, self._compile_done, 1)
            if self._live:
                self._progress.update(
                    self._compile_id, total=total, completed=total, detail=f"{total}/{total}", detail_style="green"
                )
                self._progress.stop_task(self._compile_id)
        self._log("compile", f"{self._compile_done}/{total} ({perf_counter() - self._compile_started:.1f}s)")

    def on_stage_start(self, stage: str, *, total: int | None = None, unit: str = "") -> None:
        self._stage_started[stage] = perf_counter()
        self._log(stage, f"running ({total} {unit})..." if total and unit else "running...")
        if not self._live:
            return
        with self._lock:
            self._progress.start_task(self._predict_id)
            self._progress.update(
                self._predict_id,
                completed=len(self._completed_stages),
                detail=f"{len(self._completed_stages)}/{len(_STAGES)} · {stage}",
                detail_style="cyan",
            )
            if (task_id := self._stage_ids.get(stage)) is None:
                return
            self._stage_units[stage] = unit
            self._progress.start_task(task_id)
            use_steps = bool(
                total
                and (
                    (stage in ("trunk", "diffusion") and step_callbacks_enabled())
                    or (stage == "confidence" and total > 1)
                )
            )
            if use_steps and total is not None:
                self._progress.update(
                    task_id, total=total, completed=0, detail=f"0/{total} {unit}".strip(), detail_style="cyan"
                )
            else:
                self._progress.update(task_id, total=None, detail="running", detail_style="cyan")

    def on_stage_step(self, stage: str, completed: int | float, total: int) -> None:
        if not self._live:
            return
        with self._lock:
            if (task_id := self._stage_ids.get(stage)) is None:
                return
            task = self._progress.tasks[task_id]
            safe_total = max(total, 1)
            clamped: int | float = min(max(completed, 0), safe_total)
            prev_frac = min(task.completed / task.total, 1.0) if task.total else 0.0
            if clamped / safe_total < prev_frac:
                return
            unit = self._stage_units.get(stage, "")
            self._progress.update(
                task_id,
                total=safe_total,
                completed=clamped,
                detail=f"{int(clamped)}/{safe_total} {unit}".strip(),
                detail_style="cyan",
            )

    def on_stage_done(self, stage: str) -> None:
        self._log(stage, f"done ({perf_counter() - self._stage_started.get(stage, perf_counter()):.1f}s)")
        if not self._live:
            return
        with self._lock:
            if (task_id := self._stage_ids.get(stage)) is None:
                return
            task = self._progress.tasks[task_id]
            unit = self._stage_units.get(stage, "")
            if task.total is not None and task.total > 1:
                final = int(task.total)
                self._progress.update(
                    task_id,
                    total=final,
                    completed=final,
                    detail=f"{final}/{final} {unit}".strip(),
                    detail_style="green",
                )
            else:
                self._progress.update(task_id, total=1, completed=1, detail="done", detail_style="green")
            self._progress.stop_task(task_id)
            self._completed_stages.add(stage)
            done = len(self._completed_stages)
            all_done = done >= len(_STAGES)
            self._progress.update(
                self._predict_id,
                completed=done,
                detail=f"{done}/{len(_STAGES)} stages" if all_done else f"{done}/{len(_STAGES)}",
                detail_style="green" if all_done else "cyan",
            )
            if all_done:
                self._progress.stop_task(self._predict_id)


def create_progress(
    console: Console, *, header: str, quiet: bool = False, no_progress: bool = False, remote: bool = False
) -> RichProgress:
    return RichProgress(
        console, header=header, live=console.is_terminal and not no_progress, quiet=quiet, remote=remote
    )
