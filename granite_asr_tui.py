#!/usr/bin/env python3
"""Granite Batch ASR

A local Textual TUI for sequentially transcribing a folder of recordings
with ibm-granite/granite-speech-4.1-2b on a CUDA GPU.

The application creates these folders alongside this script's working directory:
  ./audio_in
  ./transcripts

Put supported audio/video files in audio_in, then use R to scan and S to
start.  The model is deliberately loaded in float16 with low_cpu_mem_usage=True
and audio is transcribed in short overlapping chunks to keep RTX 2070 (8 GB)
VRAM use bounded.
"""

from __future__ import annotations

import gc
import logging
import math
import os
import re
import shutil
import threading
import traceback
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

# Keep Hugging Face/tokenizer progress output from corrupting the full-screen TUI.
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")

from rich.text import Text
from textual import work
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical
from textual.widgets import DataTable, Footer, Header, ProgressBar, RichLog, Static


MODEL_ID = "ibm-granite/granite-speech-4.1-2b"
TARGET_SAMPLE_RATE = 16_000

# A short chunk plus a small overlap prevents a long recording from becoming one
# massive GPU input and reduces the chance of losing words at a chunk boundary.
CHUNK_SECONDS = 25.0
OVERLAP_SECONDS = 1.0
MAX_NEW_TOKENS = 256

SUPPORTED_EXTENSIONS = {
    ".aac",
    ".flac",
    ".m4a",
    ".mp3",
    ".mp4",
    ".ogg",
    ".opus",
    ".wav",
    ".webm",
}

PENDING = "Pending"
PROCESSING = "Processing..."
COMPLETE = "✓ Complete"
FAILED = "❌ Failed"


@dataclass
class QueueItem:
    """The state of one source file as displayed in the queue table."""

    path: Path
    state: str = PENDING


@dataclass
class ASRRuntime:
    """Objects that must remain alive while the locally loaded model is in use."""

    torch: Any
    processor: Any
    model: Any
    device: str


class GraniteASRApp(App[None]):
    """A responsive Textual dashboard around one sequential ASR worker."""

    TITLE = "Granite Batch ASR"
    SUB_TITLE = "Local CUDA transcription queue"

    BINDINGS = [
        Binding("r", "refresh_queue", "Refresh queue", show=True),
        Binding("s", "start_batch", "Start batch", show=True),
        Binding("q", "quit", "Quit safely", show=True),
    ]

    CSS = """
    Screen {
        layout: vertical;
    }

    #dashboard {
        height: 1fr;
        padding: 0 1;
    }

    #queue-summary {
        height: 1;
        margin-top: 1;
        color: $text-muted;
    }

    #batch-progress {
        margin: 1 0;
    }

    #content {
        height: 1fr;
    }

    #queue-pane {
        width: 45%;
        min-width: 34;
        margin-right: 1;
    }

    #log-pane {
        width: 1fr;
    }

    .panel-title {
        height: 1;
        padding-left: 1;
        text-style: bold;
        color: $accent;
    }

    DataTable, RichLog {
        height: 1fr;
        border: round $primary;
    }
    """

    def __init__(self) -> None:
        super().__init__()
        root = Path.cwd().resolve()
        self.queue_dir = root / "audio_in"
        self.transcripts_dir = root / "transcripts"
        self.log_path = root / "granite_asr.log"
        self._file_logger = self._configure_file_logger(self.log_path)

        self.jobs: dict[Path, QueueItem] = {}
        self._runtime: ASRRuntime | None = None
        self._batch_worker: Any | None = None
        # Unlike Worker.is_running, this also covers Textual's brief PENDING state
        # between scheduling the worker and starting its thread.
        self._batch_active = False
        self._stop_requested = threading.Event()
        self._quitting = False
        self._batch_total = 0
        self._status_column: Any | None = None

    def compose(self) -> ComposeResult:
        yield Header(show_clock=True)
        with Vertical(id="dashboard"):
            yield Static(id="queue-summary")
            yield ProgressBar(total=1, show_eta=False, id="batch-progress")
            with Horizontal(id="content"):
                with Vertical(id="queue-pane"):
                    yield Static("Scanned input files", classes="panel-title")
                    yield DataTable(id="queue-table")
                with Vertical(id="log-pane"):
                    yield Static("Operation log", classes="panel-title")
                    yield RichLog(id="log-stream", wrap=True, highlight=False, markup=False)
        yield Footer()

    def on_mount(self) -> None:
        """Create required directories and render the initial scan."""
        self.queue_dir.mkdir(parents=True, exist_ok=True)
        self.transcripts_dir.mkdir(parents=True, exist_ok=True)

        table = self.query_one("#queue-table", DataTable)
        table.cursor_type = "row"
        table.zebra_stripes = True
        table.add_column("File", key="file")
        self._status_column = table.add_column("Status", key="status")

        self._append_log("Application started.")
        self._append_log(f"File log: {self.log_path}")
        self._append_log(f"Queue directory: {self.queue_dir}")
        self._append_log(f"Transcript directory: {self.transcripts_dir}")
        if shutil.which("ffmpeg") is None:
            self._append_log(
                "WARNING: ffmpeg was not found on PATH; compressed/container formats may fail to decode."
            )
        else:
            self._append_log("ffmpeg detected on PATH.")
        self._scan_queue()
        self.set_focus(table)

    # ------------------------------------------------------------------
    # UI actions and UI-only helpers
    # ------------------------------------------------------------------

    def action_refresh_queue(self) -> None:
        """Re-scan the input folder when no batch owns the table state."""
        if self._worker_is_running():
            self._append_log("Refresh ignored: the batch snapshot is currently being processed.")
            return
        self._scan_queue()

    def action_start_batch(self) -> None:
        """Start the one exclusive thread worker for the current table snapshot."""
        if self._quitting:
            return
        if self._worker_is_running():
            self._append_log("A batch is already running; processing is intentionally sequential.")
            return
        if not self.jobs:
            self._append_log("Nothing to process. Add supported files to audio_in and press R.")
            return

        # Starting a new batch intentionally processes every currently scanned file,
        # including a file whose prior run completed. This makes reprocessing explicit
        # and avoids silently treating a stale transcript as current.
        for job in self.jobs.values():
            job.state = PENDING
        self._render_table()

        self._batch_total = len(self.jobs)
        self._stop_requested.clear()
        progress = self.query_one("#batch-progress", ProgressBar)
        progress.update(total=max(1, self._batch_total), progress=0)
        self._update_queue_summary(
            f"Batch ready: 0/{self._batch_total} files finalized. Loading model in the worker..."
        )

        paths = [job.path for job in self.jobs.values()]
        self._append_log(f"Starting sequential batch of {len(paths)} file(s).")
        self._batch_active = True
        self._batch_worker = self.batch_worker(paths)

    def action_quit(self) -> None:
        """Request cancellation and only release CUDA objects at a safe boundary."""
        if self._quitting:
            return
        self._quitting = True
        if self._worker_is_running():
            self._stop_requested.set()
            self._append_log(
                "Safe shutdown requested. The active CUDA inference will finish its current chunk, "
                "then the worker will stop and release memory."
            )
            self._update_queue_summary("Stopping safely after the active chunk...")
            return

        self._append_log("Closing: releasing model and CUDA cache.")
        self._release_model_memory()
        self.exit()

    def _worker_is_running(self) -> bool:
        return self._batch_active

    def _scan_queue(self) -> None:
        """Refresh the queue model and its corresponding DataTable rows."""
        self.queue_dir.mkdir(parents=True, exist_ok=True)
        old_jobs = self.jobs
        paths = sorted(
            (
                path.resolve()
                for path in self.queue_dir.iterdir()
                if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS
            ),
            key=lambda path: path.name.casefold(),
        )
        self.jobs = {
            path: QueueItem(path=path, state=old_jobs.get(path, QueueItem(path)).state)
            for path in paths
        }
        self._render_table()
        self._update_queue_summary()
        self._append_log(f"Scan complete: found {len(paths)} supported file(s).")

    def _render_table(self) -> None:
        table = self.query_one("#queue-table", DataTable)
        table.clear(columns=False)
        for item in self.jobs.values():
            table.add_row(item.path.name, item.state, key=str(item.path))

    def _set_state_ui(self, path: Path, state: str) -> None:
        item = self.jobs.get(path)
        if item is None:
            return
        item.state = state
        try:
            table = self.query_one("#queue-table", DataTable)
            table.update_cell(str(path), self._status_column, state)
        except Exception:
            # A late update during teardown must never crash the application.
            return
        self._update_queue_summary()

    def _update_queue_summary(self, override: str | None = None) -> None:
        summary = self.query_one("#queue-summary", Static)
        if override is not None:
            summary.update(override)
            return
        states = [item.state for item in self.jobs.values()]
        summary.update(
            "Queue: "
            f"{len(states)} total  |  {states.count(PENDING)} pending  |  "
            f"{states.count(PROCESSING)} processing  |  "
            f"{states.count(COMPLETE)} complete  |  {states.count(FAILED)} failed"
        )

    @staticmethod
    def _configure_file_logger(log_path: Path) -> logging.Logger:
        """Create one UTF-8 append-only, thread-safe file logger for this app run."""
        logger = logging.getLogger(f"granite_asr.{os.getpid()}")
        logger.setLevel(logging.INFO)
        logger.propagate = False
        logger.handlers.clear()

        handler = logging.FileHandler(log_path, encoding="utf-8")
        handler.setFormatter(
            logging.Formatter(
                "%(asctime)s | %(levelname)s | %(message)s",
                datefmt="%Y-%m-%d %H:%M:%S",
            )
        )
        logger.addHandler(handler)
        return logger

    def _append_log(self, message: str) -> None:
        """Write each event to both the on-screen RichLog and persistent log file."""
        self._file_logger.info(message)
        stamp = datetime.now().strftime("%H:%M:%S")
        log = self.query_one("#log-stream", RichLog)
        log.write(Text(f"{stamp} | {message}"))

    # ------------------------------------------------------------------
    # Worker-thread to UI-thread bridges
    # ------------------------------------------------------------------

    def _log_from_worker(self, message: str) -> None:
        try:
            self.call_from_thread(self._append_log, message)
        except RuntimeError:
            # Textual may already have stopped its event loop during forced teardown.
            pass

    def _set_state_from_worker(self, path: Path, state: str) -> None:
        try:
            self.call_from_thread(self._set_state_ui, path, state)
        except RuntimeError:
            pass

    def _progress_from_worker(
        self,
        finalized_before_file: int,
        chunk_number: int,
        chunk_total: int,
        filename: str,
    ) -> None:
        try:
            self.call_from_thread(
                self._update_progress_ui,
                finalized_before_file,
                chunk_number,
                chunk_total,
                filename,
            )
        except RuntimeError:
            pass

    def _update_progress_ui(
        self,
        finalized_before_file: int,
        chunk_number: int,
        chunk_total: int,
        filename: str,
    ) -> None:
        progress = self.query_one("#batch-progress", ProgressBar)
        fraction = chunk_number / max(1, chunk_total)
        overall = min(float(self._batch_total), finalized_before_file + fraction)
        progress.update(total=max(1, self._batch_total), progress=overall)
        self._update_queue_summary(
            f"Batch: {finalized_before_file}/{self._batch_total} files finalized  |  "
            f"Processing {filename}: audio chunk {chunk_number}/{chunk_total}"
        )

    def _finish_batch_from_worker(
        self, total: int, completed: int, failed: int, cancelled: bool
    ) -> None:
        try:
            self.call_from_thread(self._finish_batch_ui, total, completed, failed, cancelled)
        except RuntimeError:
            pass

    def _finish_batch_ui(self, total: int, completed: int, failed: int, cancelled: bool) -> None:
        self._batch_active = False
        self._batch_worker = None
        progress = self.query_one("#batch-progress", ProgressBar)
        finalized = completed + failed
        progress.update(total=max(1, total), progress=finalized)

        if cancelled:
            self._append_log(
                f"Batch stopped safely: {finalized}/{total} file(s) finalized "
                f"({completed} complete, {failed} failed)."
            )
        else:
            self._append_log(
                f"Batch finished: {completed} complete, {failed} failed, {total} total."
            )
        self._update_queue_summary()

        if self._quitting:
            self._append_log("Worker has stopped. Releasing model and CUDA cache now.")
            self._release_model_memory()
            self.exit()
        elif not cancelled:
            self._append_log("Model remains loaded for another batch. Press Q to release GPU memory and exit.")

    # ------------------------------------------------------------------
    # One sequential Textual worker thread
    # ------------------------------------------------------------------

    @work(thread=True, exclusive=True, group="granite-asr", exit_on_error=False)
    def batch_worker(self, paths: list[Path]) -> None:
        """Load/reuse Granite and process the immutable batch snapshot sequentially."""
        total = len(paths)
        completed = 0
        failed = 0
        cancelled = False

        if self._stop_requested.is_set():
            self._finish_batch_from_worker(total, completed, failed, cancelled=True)
            return

        try:
            runtime = self._get_or_load_runtime()
        except Exception as exc:  # Model/download/CUDA errors make this batch impossible.
            if self._stop_requested.is_set():
                self._finish_batch_from_worker(total, completed, failed, cancelled=True)
                return
            self._log_exception("Unable to initialize Granite ASR", exc)
            for path in paths:
                self._set_state_from_worker(path, FAILED)
            failed = total
            # A partial model load can hold VRAM. It is safe to clear here because this
            # worker has not entered inference.
            self._release_model_memory()
            self._finish_batch_from_worker(total, completed, failed, cancelled=False)
            return

        for path in paths:
            if self._stop_requested.is_set():
                cancelled = True
                break

            self._set_state_from_worker(path, PROCESSING)
            self._log_from_worker(f"Processing: {path}")
            try:
                transcript = self._transcribe_file(path, runtime, completed)
                if self._stop_requested.is_set() or transcript is None:
                    cancelled = True
                    self._set_state_from_worker(path, PENDING)
                    self._log_from_worker(f"Stopped before writing a partial transcript for: {path.name}")
                    break

                output_path = self.transcripts_dir / f"{path.stem}.txt"
                self._write_transcript_atomically(output_path, transcript)
                completed += 1
                self._set_state_from_worker(path, COMPLETE)
                self._log_from_worker(f"Saved raw transcript: {output_path}")
            except Exception as exc:
                failed += 1
                self._set_state_from_worker(path, FAILED)
                self._log_exception(f"Failed: {path.name}", exc)
            finally:
                # Inputs, generation caches, and temporary tensors have been released
                # by _infer_chunk. Emptying unused allocations is useful on an 8 GB GPU.
                self._empty_cuda_cache(runtime.torch)

        if self._stop_requested.is_set():
            cancelled = True
        self._finish_batch_from_worker(total, completed, failed, cancelled)

    # ------------------------------------------------------------------
    # ASR runtime, audio pipeline, and output operations (worker only)
    # ------------------------------------------------------------------

    def _get_or_load_runtime(self) -> ASRRuntime:
        """Import dependencies lazily and load the model once onto CUDA:0."""
        if self._runtime is not None:
            self._log_from_worker("Reusing the Granite model already resident in CUDA memory.")
            return self._runtime

        self._log_from_worker("Importing PyTorch, Transformers, and librosa dependencies...")
        import torch
        from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA is unavailable. This application requires an NVIDIA CUDA-enabled "
                "PyTorch installation; refusing an impractically slow CPU fallback."
            )

        torch.cuda.set_device(0)
        properties = torch.cuda.get_device_properties(0)
        total_gib = properties.total_memory / (1024**3)
        self._log_from_worker("CUDA initialization complete.")
        self._log_from_worker(
            f"CUDA device 0: {torch.cuda.get_device_name(0)} | "
            f"compute capability {properties.major}.{properties.minor} | "
            f"VRAM {total_gib:.2f} GiB | PyTorch CUDA {torch.version.cuda}"
        )
        if total_gib < 7.5:
            self._log_from_worker("WARNING: GPU reports less than 8 GiB VRAM; inference may run out of memory.")

        self._empty_cuda_cache(torch)
        self._log_from_worker(f"Loading processor: {MODEL_ID}")
        processor = AutoProcessor.from_pretrained(MODEL_ID)
        self._log_from_worker(
            "Loading model on CUDA:0 with torch.float16 and low_cpu_mem_usage=True..."
        )

        # These two options are deliberate hard constraints for an RTX 2070 with 8 GB
        # of VRAM. The explicit Accelerate device map places all model modules locally
        # on GPU 0 instead of silently falling back to CPU/disk offload.
        model = AutoModelForSpeechSeq2Seq.from_pretrained(
            MODEL_ID,
            torch_dtype=torch.float16,
            low_cpu_mem_usage=True,
            device_map={"": 0},
        )
        model.eval()

        self._runtime = ASRRuntime(
            torch=torch,
            processor=processor,
            model=model,
            device="cuda:0",
        )
        self._log_from_worker("Granite ASR model is ready for float16 CUDA inference.")
        return self._runtime

    def _transcribe_file(
        self, path: Path, runtime: ASRRuntime, finalized_before_file: int
    ) -> str | None:
        """Decode/resample a file to 16 kHz and transcribe bounded overlapping chunks."""
        import librosa
        import numpy as np

        self._log_from_worker(
            f"Decoding and resampling to mono {TARGET_SAMPLE_RATE} Hz with librosa: {path.name}"
        )
        # librosa delegates compressed/container decoding to its available backends
        # (including ffmpeg/audioread where applicable) and returns float32 mono audio.
        audio, sample_rate = librosa.load(
            str(path), sr=TARGET_SAMPLE_RATE, mono=True, dtype=np.float32
        )
        if sample_rate != TARGET_SAMPLE_RATE:
            raise RuntimeError(
                f"Resampling invariant failed: expected {TARGET_SAMPLE_RATE} Hz, got {sample_rate} Hz."
            )
        audio = np.ascontiguousarray(audio, dtype=np.float32)
        if audio.size == 0:
            raise ValueError("Decoded audio is empty.")
        if not np.isfinite(audio).all():
            raise ValueError("Decoded audio contains NaN or infinity values.")

        duration = audio.size / TARGET_SAMPLE_RATE
        chunk_samples = int(CHUNK_SECONDS * TARGET_SAMPLE_RATE)
        step_samples = int((CHUNK_SECONDS - OVERLAP_SECONDS) * TARGET_SAMPLE_RATE)
        if step_samples <= 0:
            raise RuntimeError("Chunk configuration is invalid: overlap must be shorter than a chunk.")
        chunk_total = self._chunk_count(audio.size, chunk_samples, step_samples)
        self._log_from_worker(
            f"Decoded {duration:.1f} seconds ({audio.size:,} samples); using {chunk_total} GPU chunk(s)."
        )

        prompt = self._build_transcription_prompt(runtime.processor)
        transcript = ""
        start = 0
        chunk_number = 0
        try:
            while True:
                if self._stop_requested.is_set():
                    return None

                end = min(start + chunk_samples, audio.size)
                chunk = np.ascontiguousarray(audio[start:end], dtype=np.float32)
                chunk_number += 1
                chunk_text = self._infer_chunk(chunk, prompt, runtime)
                transcript = self._merge_overlapped_text(transcript, chunk_text)
                self._progress_from_worker(
                    finalized_before_file, chunk_number, chunk_total, path.name
                )

                if end >= audio.size:
                    break
                start += step_samples
        finally:
            # Do not retain multi-hour PCM arrays after this source file is done.
            del audio

        return transcript.strip()

    @staticmethod
    def _chunk_count(total_samples: int, chunk_samples: int, step_samples: int) -> int:
        """Count exactly the chunks emitted by _transcribe_file's loop."""
        if total_samples <= chunk_samples:
            return 1
        return 1 + math.ceil((total_samples - chunk_samples) / step_samples)

    @staticmethod
    def _build_transcription_prompt(processor: Any) -> str:
        """Build the Granite chat template documented for punctuated ASR."""
        user_prompt = "<|audio|>transcribe the speech with proper punctuation and capitalization."
        chat = [{"role": "user", "content": user_prompt}]
        return processor.tokenizer.apply_chat_template(
            chat, tokenize=False, add_generation_prompt=True
        )

    def _infer_chunk(self, audio_chunk: Any, prompt: str, runtime: ASRRuntime) -> str:
        """Run one short waveform through Granite and immediately release temporaries."""
        torch = runtime.torch
        waveform = None
        model_inputs = None
        output_ids = None
        try:
            # Granite's processor examples use a [channels, samples] tensor at 16 kHz.
            waveform = torch.from_numpy(audio_chunk).unsqueeze(0)
            model_inputs = runtime.processor(
                prompt, waveform, device=runtime.device, return_tensors="pt"
            ).to(runtime.device)
            with torch.inference_mode():
                output_ids = runtime.model.generate(
                    **model_inputs,
                    max_new_tokens=MAX_NEW_TOKENS,
                    do_sample=False,
                    num_beams=1,
                )

            # generate() includes the prompt token IDs; only decode newly generated IDs.
            input_token_count = model_inputs["input_ids"].shape[-1]
            generated_tokens = output_ids[:, input_token_count:]
            return runtime.processor.tokenizer.batch_decode(
                generated_tokens, add_special_tokens=False, skip_special_tokens=True
            )[0].strip()
        finally:
            # Explicit references prevent a long queue from retaining tensors between chunks.
            waveform = None
            model_inputs = None
            output_ids = None
            self._empty_cuda_cache(torch)

    @staticmethod
    def _merge_overlapped_text(existing: str, incoming: str) -> str:
        """Remove an exact word overlap introduced by the 1-second audio overlap."""
        incoming = incoming.strip()
        if not incoming:
            return existing.strip()
        if not existing.strip():
            return incoming

        old_words = existing.split()
        new_words = incoming.split()
        max_overlap = min(18, len(old_words), len(new_words))

        def normalise(word: str) -> str:
            return re.sub(r"[^\w]+", "", word, flags=re.UNICODE).casefold()

        for count in range(max_overlap, 0, -1):
            old_tail = [normalise(word) for word in old_words[-count:]]
            new_head = [normalise(word) for word in new_words[:count]]
            if old_tail == new_head and all(old_tail):
                remainder = " ".join(new_words[count:])
                return f"{existing.rstrip()} {remainder}".strip()
        return f"{existing.rstrip()} {incoming}".strip()

    def _write_transcript_atomically(self, output_path: Path, transcript: str) -> None:
        """Publish only a fully completed UTF-8 raw transcript, never a partial file."""
        output_path.parent.mkdir(parents=True, exist_ok=True)
        temporary_path = output_path.with_name(f".{output_path.name}.{os.getpid()}.part")
        temporary_path.write_text(transcript.strip() + "\n", encoding="utf-8")
        temporary_path.replace(output_path)

    def _log_exception(self, context: str, exc: BaseException) -> None:
        self._log_from_worker(f"{context}: {type(exc).__name__}: {exc}")
        for line in traceback.format_exception(type(exc), exc, exc.__traceback__):
            for rendered_line in line.rstrip().splitlines():
                self._log_from_worker(f"  {rendered_line}")

    @staticmethod
    def _empty_cuda_cache(torch: Any) -> None:
        try:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            # Cache cleanup should never hide the actual audio/model error.
            pass

    def _release_model_memory(self) -> None:
        """Release model references and return cached CUDA allocations to the driver."""
        runtime = self._runtime
        self._runtime = None
        if runtime is not None:
            runtime.model = None
            runtime.processor = None
        gc.collect()

        torch = runtime.torch if runtime is not None else None
        if torch is not None:
            try:
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                    torch.cuda.empty_cache()
                    torch.cuda.ipc_collect()
            except Exception:
                pass

    def _close_file_logger(self) -> None:
        """Flush and close only this application's handler during Textual teardown."""
        for handler in list(self._file_logger.handlers):
            try:
                handler.flush()
                handler.close()
            finally:
                self._file_logger.removeHandler(handler)

    def on_unmount(self) -> None:
        """Best-effort cleanup for non-Q exits; process exit also releases CUDA memory."""
        self._stop_requested.set()
        if not self._worker_is_running():
            self._release_model_memory()
        self._close_file_logger()


if __name__ == "__main__": 
    GraniteASRApp().run()

