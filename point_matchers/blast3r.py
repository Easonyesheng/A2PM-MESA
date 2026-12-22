"""Point matcher adapter that delegates BLASt3R inference to its own env."""

import atexit
import base64
import json
import io
from pathlib import Path
import subprocess
from typing import Any, List, Optional

import cv2
import numpy as np

from .abstract_point_matcher import AbstractPointMatcher


class Blast3rMatcher(AbstractPointMatcher):
    """Run the ee_recon BLASt3R checkpoint as a dense A2PM point matcher.

    The matcher process uses sgam_aspan; the long-lived worker uses the
    mast3r-slam environment required by ee-blast3r's Python/CUDA dependencies.
    Input arrays follow this repo's OpenCV BGR convention. Returned points are
    mapped back to the original crop pixel coordinates.
    """

    def __init__(
        self,
        weight_path: str,
        device: str = "cuda",
        input_size: int = 512,
        flow_score_threshold: float = 0.05,
        sample_stride: int = 4,
        conda_env: str = "mast3r-slam",
    ) -> None:
        super().__init__()
        self.weight_path = str(Path(weight_path).expanduser().resolve())
        self.device = device
        self.input_size = int(input_size)
        self.flow_score_threshold = float(flow_score_threshold)
        self.sample_stride = max(1, int(sample_stride))
        self.conda_env = conda_env
        self._name = "Blast3rMatcher"
        self._worker = None
        self._worker_script = Path(__file__).resolve().parents[1] / "scripts" / "blast3r_point_worker.py"
        if not Path(self.weight_path, "config.json").is_file():
            raise FileNotFoundError(f"BLASt3R checkpoint config not found under {self.weight_path}")
        if not self._worker_script.is_file():
            raise FileNotFoundError(f"BLASt3R worker script not found: {self._worker_script}")
        atexit.register(self.close)

    def _start_worker(self) -> None:
        if self._worker is not None and self._worker.poll() is None:
            return
        command = [
            "conda", "run", "--no-capture-output", "-n", self.conda_env,
            "python", "-u", str(self._worker_script),
            "--weight-path", self.weight_path,
            "--input-size", str(self.input_size),
            "--flow-score-threshold", str(self.flow_score_threshold),
            "--sample-stride", str(self.sample_stride),
            "--device", self.device,
        ]
        self._worker = subprocess.Popen(
            command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=None, text=True, bufsize=1,
        )
        ready = self._worker.stdout.readline()
        try:
            payload = json.loads(ready)
        except json.JSONDecodeError as exc:
            self.close()
            raise RuntimeError(f"BLASt3R worker failed during startup: {ready.strip()}") from exc
        if not payload.get("ready"):
            self.close()
            raise RuntimeError(f"BLASt3R worker startup error: {payload.get('error', payload)}")

    def close(self) -> None:
        worker = self._worker
        self._worker = None
        if worker is None:
            return
        if worker.poll() is None:
            try:
                worker.stdin.write(json.dumps({"command": "quit"}) + "\n")
                worker.stdin.flush()
                worker.wait(timeout=10)
            except Exception:
                worker.terminate()
                try:
                    worker.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    worker.kill()
        for stream in (worker.stdin, worker.stdout):
            if stream is not None:
                stream.close()

    def match(
        self,
        img0: np.ndarray,
        img1: np.ndarray,
        mask0: Optional[Any] = None,
        mask1: Optional[Any] = None,
    ) -> List[List[float]]:
        if img0.shape[:2] != img1.shape[:2]:
            raise ValueError(f"BLASt3R expects equal-sized crops, got {img0.shape} and {img1.shape}")
        self._start_worker()
        encoded = []
        for image in (img0, img1):
            ok, data = cv2.imencode(".png", image, [cv2.IMWRITE_PNG_COMPRESSION, 1])
            if not ok:
                raise RuntimeError("Failed to encode an image crop for BLASt3R")
            encoded.append(base64.b64encode(data).decode("ascii"))
        request = {"image0": encoded[0], "image1": encoded[1]}
        self._worker.stdin.write(json.dumps(request) + "\n")
        self._worker.stdin.flush()
        line = self._worker.stdout.readline()
        try:
            result = json.loads(line)
        except json.JSONDecodeError as exc:
            self.close()
            raise RuntimeError(f"Invalid response from BLASt3R worker: {line.strip()}") from exc
        if "error" in result:
            raise RuntimeError(f"BLASt3R inference failed: {result['error']}")
        self.matched_corrs = result["matches"]
        if len(self.matched_corrs) > self.match_num:
            indices = np.linspace(0, len(self.matched_corrs) - 1, self.match_num, dtype=int)
            self.matched_corrs = [self.matched_corrs[i] for i in indices]
        self.corrs = self.matched_corrs
        return self.matched_corrs

    def match_dense(self, img0: np.ndarray, img1: np.ndarray) -> dict:
        """Return an unstrided dense absolute-flow field for an equal-sized crop pair.

        The returned flow is indexed on image1's BLASt3R model grid and stores
        absolute coordinates in image0's model grid. ``transform0`` and
        ``transform1`` map original crop pixel coordinates to those model grids.
        This low-level contract deliberately does not imply DMESA region fusion.
        """
        if img0.shape[:2] != img1.shape[:2]:
            raise ValueError(f"BLASt3R expects equal-sized crops, got {img0.shape} and {img1.shape}")
        self._start_worker()
        encoded = []
        for image in (img0, img1):
            ok, data = cv2.imencode(".png", image, [cv2.IMWRITE_PNG_COMPRESSION, 1])
            if not ok:
                raise RuntimeError("Failed to encode an image crop for BLASt3R")
            encoded.append(base64.b64encode(data).decode("ascii"))
        self._worker.stdin.write(json.dumps({"image0": encoded[0], "image1": encoded[1], "return_dense": True}) + "\n")
        self._worker.stdin.flush()
        line = self._worker.stdout.readline()
        try:
            result = json.loads(line)
        except json.JSONDecodeError as exc:
            self.close()
            raise RuntimeError(f"Invalid response from BLASt3R worker: {line.strip()}") from exc
        if "error" in result:
            raise RuntimeError(f"BLASt3R inference failed: {result['error']}")
        if "dense_npz" not in result:
            raise RuntimeError("Worker response omitted dense flow")
        with np.load(io.BytesIO(base64.b64decode(result["dense_npz"]))) as payload:
            return {key: payload[key].copy() for key in payload.files}
