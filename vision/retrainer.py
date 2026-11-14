"""Retrain the recognizer in a background thread while the app keeps running."""
from __future__ import annotations

import threading
import traceback
from datetime import datetime
from typing import Callable

import config


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


class Retrainer:
    def __init__(self, on_success: Callable[[], None] | None = None, epochs: int | None = None,
                 device: str | None = None, log: Callable[[str], None] = print):
        self.on_success = on_success
        self.epochs = epochs or config.AUTO_RETRAIN_EPOCHS
        self.device = device
        self.log = log
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._running = False
        self._again = False
        self._status = {"state": "idle", "reason": None, "started_at": None, "finished_at": None,
                        "epoch": None, "epochs": None, "last_result": None, "last_error": None}

    @property
    def status(self) -> dict:
        with self._lock:
            return dict(self._status)

    @property
    def busy(self) -> bool:
        with self._lock:
            return self._running

    def request(self, reason: str = "", epochs: int | None = None) -> str:
        """Start retraining. If it is already running, run once more when it finishes."""
        with self._lock:
            if self._running:
                self._again = True
                return "queued"
            self._running = True
            self._status.update(state="training", reason=reason, started_at=_now(), epoch=0,
                                epochs=epochs or self.epochs, last_error=None)
            self._thread = threading.Thread(target=self._run, args=(epochs,), daemon=True, name="retrainer")
            self._thread.start()
            return "started"

    def wait(self, timeout: float | None = None) -> bool:
        thread = self._thread
        if thread is not None:
            thread.join(timeout)
        return not self.busy

    def _progress(self, epoch: int, total: int, row: dict) -> None:
        with self._lock:
            self._status.update(epoch=epoch, epochs=total)

    def _run(self, epochs: int | None) -> None:
        from vision.training import NotEnoughData, train_recognizer

        while True:
            try:
                result = train_recognizer(epochs=epochs or self.epochs, device=self.device, warm_start=True,
                                          log=lambda m: self.log(f"[retrain] {m}"), progress=self._progress)
                with self._lock:
                    self._status["last_result"] = {k: result[k] for k in
                                                   ("classes", "val_accuracy", "epochs_run", "trained_at")}
                if self.on_success:
                    self.on_success()
            except NotEnoughData as exc:
                self.log(f"[retrain] {exc}")
                with self._lock:
                    self._status["last_error"] = str(exc)
            except Exception as exc:
                self.log(f"[retrain] failed:\n{traceback.format_exc()}")
                with self._lock:
                    self._status["last_error"] = f"{type(exc).__name__}: {exc}"
            with self._lock:
                if self._again:
                    self._again = False
                    self._status.update(state="training", started_at=_now(), epoch=0)
                    continue
                self._running = False
                self._status.update(state="idle", finished_at=_now(), epoch=None)
                return
