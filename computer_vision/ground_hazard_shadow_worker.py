"""Optional experimental ground hazard background worker.

Predictions are logged only.
No navigation or voice authority.
"""

import os
import json
import threading
import uuid

from datetime import datetime
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor


ROOT = Path(__file__).resolve().parents[1]

LOG_DIR = ROOT / "runs/v1828_shadow_integration"

LOG_FILE = LOG_DIR / "live_shadow_results.jsonl"


class GroundHazardShadowWorker:

    def __init__(self, enabled=False):

        self.enabled = bool(enabled)
        self._executor = None
        self._detector = None
        self._future = None
        self._closed = False
        self._lock = threading.Lock()

    def submit(self, frame, trial_timestamp):

        if not self.enabled:
            return "disabled"

        try:
            with self._lock:

                if self._closed:
                    return "closed"

                if (
                    self._future is not None
                    and not self._future.done()
                ):
                    return "skipped_busy"

                if self._executor is None:
                    self._executor = ThreadPoolExecutor(
                        max_workers=1,
                        thread_name_prefix="hazard_shadow"
                    )

                frame_copy = frame.copy()

                self._future = self._executor.submit(
                    self._process,
                    frame_copy,
                    trial_timestamp
                )

            return "submitted"

        except Exception as error:

            print(
                "[Ground Hazard Shadow] Submission failed:",
                error
            )

            return "submission_error"

    def _process(self, frame, trial_timestamp):

        try:
            if self._detector is None:

                from computer_vision.ground_hazard_detector import (
                    GroundHazardShadowDetector
                )

                self._detector = (
                    GroundHazardShadowDetector()
                )

            result = self._detector.detect(frame)

            record = {
                "event_id": uuid.uuid4().hex,
                "timestamp": datetime.now().isoformat(
                    timespec="microseconds"
                ),
                "trial_timestamp": trial_timestamp,
                "integration_mode": "shadow_only",
                "navigation_authority": False,
                "voice_warning_authority": False,
                "clear_path_inference_allowed": False,
                "result": result
            }

            LOG_DIR.mkdir(
                parents=True,
                exist_ok=True
            )

            with LOG_FILE.open(
                "a", encoding="utf-8"
            ) as file:

                file.write(
                    json.dumps(
                        record,
                        allow_nan=False
                    ) + "\n"
                )

            print(
                "\n[Ground Hazard Shadow] "
                f"Status: {result['status']} | "
                f"Detections: {result['detection_count']} | "
                f"Latency: {result['latency_ms']} ms"
            )

            print(
                "[Ground Hazard Shadow] "
                "Experimental only. Navigation unchanged."
            )

        except Exception as error:

            print(
                "\n[Ground Hazard Shadow] Worker failed:",
                error
            )

    def close(self):

        with self._lock:

            self._closed = True
            executor = self._executor

        if executor is not None:

            executor.shutdown(
                wait=False,
                cancel_futures=True
            )
