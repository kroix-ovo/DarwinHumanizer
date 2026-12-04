"""Detector adapters, frozen artifact identities, and coverage-aware scoring."""
import argparse
import asyncio
import hashlib
import importlib.metadata
import json
import math
import os
import re
import runpy
import threading
import time
from pathlib import Path

import httpx

from .document import digest, word_count

ETTIN = ("nakas/gpttrace-ettin150-text-v5e", "9dadc95474b74a7be285866203788a6568b3c216")
BINOCULARS_REV = "c8ae2f90d50ee696418bc71d8d9e5020e5f9d7b8"
FALCONS = (
    ("tiiuae/falcon-7b", "ec89142b67d748a1865ea4451372db8313ada0d8"),
    ("tiiuae/falcon-7b-instruct", "8782b5c5d8c9290412416618f36a133653e85285"),
)
ETTIN_FILES = {
    "onnx/model_quantized.onnx": "7614677d23d9f15595fe0b1a0a824260039a78bf05a62400fdde1724150f5ec9",
    "tokenizer.json": "02687599536b9cd37d3352b2e1f44fc96e6c13f8",
    "normalize.py": "631790adf653915a0c405a4bde757323d9baad6f",
}
FALCON_HASHES = (
    ("02ebbe9c76d5f574bbacc8193a21e08246905e05b8e66d21a3149fd0ead3a636",
     "b40ecba13b10a02a867975f8b6d76833e71987a49539d09e9d276ff9ef955a45"),
    ("b4515a8e32f81ab4fef65e10891fdb188bc45c4195620d447bc3263e132d9de5",
     "d68a175bf005c2dd7fdd9956227b5691802c8d5a5b03897ed107e591017b33ea"),
)
BINOCULARS_CUTOFF = 0.8536432310785527
WINDOW_POLICY = "sentence-overlap-v1"
POLICY_REVISION = "darwinwrite-detectors-v1"
MAX_TOKENS = 512
MAX_WINDOWS = 64
SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?])\s+|(?:\r?\n){2,}")


class CoverageError(ValueError):
    pass


def verify_artifact(path, expected):
    path = Path(path)
    with path.open("rb") as file:
        if len(expected) == 40:
            value = hashlib.sha1(f"blob {path.stat().st_size}\0".encode())
            for block in iter(lambda: file.read(1024 * 1024), b""):
                value.update(block)
        else:
            value = hashlib.file_digest(file, "sha256")
    if value.hexdigest() != expected:
        raise RuntimeError(f"Artifact hash mismatch for {path.name}.")


def windows(text, token_count, limit=MAX_TOKENS):
    """Return character ranges of exact slices that cover the input without truncation."""
    if not text.strip():
        raise CoverageError("empty")
    boundaries = [0, *(match.end() for match in SENTENCE_BOUNDARY.finditer(text))]
    if boundaries[-1] != len(text):
        boundaries.append(len(text))
    start_index = 0
    ranges = []
    while start_index < len(boundaries) - 1:
        start = boundaries[start_index]
        stop_index = start_index + 1
        end = boundaries[stop_index]
        if token_count(text[start:end]) > limit:
            while start < end:
                low, high, fit = start + 1, end, start
                while low <= high:
                    mid = (low + high) // 2
                    if token_count(text[start:mid]) <= limit:
                        fit, low = mid, mid + 1
                    else:
                        high = mid - 1
                if fit <= start:
                    raise CoverageError("token window could not advance")
                ranges.append((start, fit))
                if len(ranges) > MAX_WINDOWS:
                    raise CoverageError("document exceeds window budget")
                start = fit
            start_index = stop_index
            continue
        while stop_index + 1 < len(boundaries) and token_count(text[start:boundaries[stop_index + 1]]) <= limit:
            stop_index += 1
        ranges.append((start, boundaries[stop_index]))
        if len(ranges) > MAX_WINDOWS:
            raise CoverageError("document exceeds window budget")
        overlap = (stop_index - start_index >= 2 and stop_index < len(boundaries) - 1 and
                   token_count(text[boundaries[stop_index - 1]:boundaries[stop_index + 1]]) <= limit)
        start_index = stop_index - 1 if overlap else stop_index
    return ranges


def profile(window_count, words):
    if window_count == 1:
        return "single"
    return "multi_150_800" if words <= 800 else "multi_801_2400"


def detector_result(name, text, scores=(), *, words=0, thresholds=None, error=None, elapsed=0):
    higher_ai = name == "ettin"
    scores = list(scores)
    coverage = 0
    for window in scores:
        if window["start"] > coverage or window["end"] <= coverage or not math.isfinite(window["score"]):
            error = "invalid window coverage or score"
            break
        coverage = window["end"]
    full = bool(scores) and coverage == len(text) and scores[0]["start"] == 0 and not error
    raw = (max if higher_ai else min)(w["score"] for w in scores) if full else None
    band = profile(len(scores), words) if full else None
    threshold = (thresholds or {}).get(band)
    if error:
        status = "unavailable"
    elif words < 150:
        status = "inconclusive_short"
    elif not full or threshold is None:
        status = "inconclusive"
    else:
        is_pass = raw <= threshold if higher_ai else raw >= threshold
        status = "pass" if is_pass else "fail"
    return {"name": name, "hash": digest(text), "direction": "higher_ai" if higher_ai else "lower_ai",
            "score": raw, "threshold": threshold, "profile": band, "status": status,
            "coverage": coverage, "text_length": len(text), "windows": scores, "error": error, "seconds": elapsed}


def runtime_versions():
    result = {}
    for package in ("onnxruntime", "tokenizers", "numpy"):
        try:
            result[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            result[package] = None
    return result


def read_profiles(path):
    if not path:
        return {}, {}
    with Path(path).open(encoding="utf-8") as file:
        configuration = json.load(file)
    if (configuration.get("window_policy") != WINDOW_POLICY or
            configuration.get("detector_revision") != POLICY_REVISION or
            configuration.get("ettin_runtime") != runtime_versions() or not configuration.get("calibration_id")):
        raise ValueError("Detector calibration does not match the scoring runtime.")
    thresholds = {"ettin": {}, "binoculars": {}}
    for band, values in configuration["profiles"].items():
        if band not in ("single", "multi_150_800", "multi_801_2400"):
            raise ValueError("Unknown detector length profile.")
        ettin, bino = values["ettin"], values["binoculars"]
        if not 0 <= ettin <= 1 or not math.isfinite(bino) or bino < 0:
            raise ValueError("Invalid calibrated threshold.")
        if band == "single" and bino != BINOCULARS_CUTOFF:
            raise ValueError("Single-window Binoculars must use its pinned cutoff.")
        thresholds["ettin"][band], thresholds["binoculars"][band] = ettin, bino
    return thresholds, configuration


class Ettin:
    def __init__(self, directory):
        self.directory = Path(directory) if directory else None
        self.session = None
        self.lock = threading.Lock()

    def load(self):
        import onnxruntime as ort
        from tokenizers import Tokenizer

        if self.directory is None:
            raise FileNotFoundError("Ettin model cache is not configured.")
        for name, expected in ETTIN_FILES.items():
            verify_artifact(self.directory / name, expected)
        normalize = runpy.run_path(str(self.directory / "normalize.py"))["normalize_text"]
        tokenizer = Tokenizer.from_file(str(self.directory / "tokenizer.json"))
        options = ort.SessionOptions()
        options.intra_op_num_threads = max(1, min(os.cpu_count() or 1, 4))
        session = ort.InferenceSession(str(self.directory / "onnx/model_quantized.onnx"),
                                       sess_options=options, providers=["CPUExecutionProvider"])
        self.normalize, self.tokenizer, self.session = normalize, tokenizer, session

    def score(self, text):
        import numpy as np

        with self.lock:
            if self.session is None:
                self.load()

            def ids(part):
                return self.tokenizer.encode(self.normalize(part)).ids

            result = []
            for start, end in windows(text, lambda part: len(ids(part))):
                encoded = np.asarray([ids(text[start:end])], dtype=np.int64)
                feeds = {
                    item.name: np.ones_like(encoded) if "mask" in item.name else encoded
                    for item in self.session.get_inputs()
                }
                human, ai = self.session.run(None, feeds)[0][0]
                diff = float(ai) - float(human)
                score = 1 / (1 + math.exp(-max(-700, min(700, diff))))
                result.append({"start": start, "end": end, "score": score})
            return result


class Detectors:
    def __init__(self):
        default = Path(os.environ.get("DARWINWRITE_DATA", "data")) / "ettin"
        self.ettin = Ettin(os.environ.get("DARWINWRITE_ETTIN_DIR", str(default)))
        self.worker = os.environ.get("DARWINWRITE_BINOCULARS_URL", "").rstrip("/")
        self.thresholds, self.calibration = read_profiles(os.environ.get("DARWINWRITE_CALIBRATION"))
        self.gpu_hourly_cost = float(os.environ["DARWINWRITE_GPU_USD_PER_HOUR"]) if os.environ.get("DARWINWRITE_GPU_USD_PER_HOUR") else None
        if self.gpu_hourly_cost is not None and (not math.isfinite(self.gpu_hourly_cost) or self.gpu_hourly_cost < 0):
            raise ValueError("GPU hourly cost must be finite and nonnegative.")

    def manifest(self):
        return {"ettin": ETTIN, "ettin_artifacts": ETTIN_FILES, "ettin_runtime": runtime_versions(),
                "binoculars": {"code": BINOCULARS_REV, "models": FALCONS, "shards": FALCON_HASHES,
                               "dtype": "bfloat16", "torch": "2.8.0", "transformers": "4.57.6"},
                "revision": POLICY_REVISION, "window_policy": WINDOW_POLICY, "token_limit": MAX_TOKENS,
                "thresholds": self.thresholds, "calibration_id": self.calibration.get("calibration_id")}

    async def score(self, name, text, words, timeout):
        started = time.monotonic()
        compute_seconds = None
        try:
            async with asyncio.timeout(max(0, timeout)):
                if name == "ettin":
                    values = await asyncio.to_thread(self.ettin.score, text)
                elif self.worker:
                    async with httpx.AsyncClient(timeout=None) as client:
                        response = await client.post(self.worker + "/score", json={"text": text})
                        if response.status_code == 422:
                            raise CoverageError("Binoculars could not score every window.")
                        response.raise_for_status()
                        data = response.json()
                    if (data["revision"], data["hash"]) != (POLICY_REVISION, digest(text)):
                        raise ValueError("Worker revision or input hash differs.")
                    values = data["windows"]
                    compute_seconds = data["compute_seconds"]
                    if not math.isfinite(compute_seconds) or compute_seconds < 0:
                        raise ValueError("Worker returned invalid timing.")
                else:
                    raise FileNotFoundError("Binoculars GPU worker is unconfigured.")
            return detector_result(name, text, values, words=words, thresholds=self.thresholds.get(name),
                                   elapsed=time.monotonic() - started) | {"gpu_compute_seconds": compute_seconds}
        except FileNotFoundError:
            error = "Detector artifacts or worker are unconfigured."
        except CoverageError as exc:
            return detector_result(name, text, words=words, elapsed=time.monotonic() - started) | {"error": str(exc)}
        except TimeoutError:
            error = "Detector timed out."
        except (httpx.HTTPError, ValueError, RuntimeError, ImportError, KeyError, TypeError):
            error = "Detector inference failed or its revision differs."
        return detector_result(name, text, words=words, error=error, elapsed=time.monotonic() - started)


def fetch_ettin(directory):
    from huggingface_hub import snapshot_download

    directory = Path(directory)
    snapshot_download(ETTIN[0], revision=ETTIN[1], allow_patterns=list(ETTIN_FILES) + ["README.md"],
                      local_dir=directory)
    for name, checksum in ETTIN_FILES.items():
        verify_artifact(directory / name, checksum)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", nargs="?", default="data/ettin")
    fetch_ettin(parser.parse_args().directory)
