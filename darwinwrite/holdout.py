"""Offline Fast-DetectGPT evaluation. This module is independent of the search runner."""
import argparse
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path

from .detectors import CoverageError, windows
from .document import digest, validate_source

CODE_REVISION = "971b05202bac2bb504d60c0ac0812fea7a8f7c82"
MODEL = "EleutherAI/gpt-neo-2.7B"
WEIGHT_REVISION = "e24fa291132763e59f4a5422741b424fb5d59056"


class FastDetectGPT:
    def __init__(self, device):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.model = AutoModelForCausalLM.from_pretrained(
            MODEL, revision=WEIGHT_REVISION, use_safetensors=True, trust_remote_code=False,
            torch_dtype=torch.bfloat16 if device == "cuda" else torch.float32,
            device_map={"": device},
        ).eval()
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=WEIGHT_REVISION, trust_remote_code=False)
        self.device = device

    def score(self, text):
        """Compute the upstream analytic discrepancy, using the same model for both roles."""
        torch = self.torch
        scores = []
        with torch.inference_mode():
            for begin, end in windows(text, lambda part: len(self.tokenizer.encode(part))):
                ids = self.tokenizer(text[begin:end], return_tensors="pt").input_ids.to(self.device)
                if ids.shape[1] < 2:
                    raise CoverageError("a window contains fewer than two tokens")
                logits = self.model(ids, use_cache=False).logits[:, :-1].float()
                probabilities = torch.softmax(logits, dim=-1)
                logs = torch.log_softmax(logits, dim=-1)
                likelihood = logs.gather(dim=-1, index=ids[:, 1:, None]).squeeze(-1)
                mean = (probabilities * logs).sum(dim=-1)
                variance = (probabilities * logs.square()).sum(dim=-1) - mean.square()
                value = ((likelihood - mean).sum(dim=-1) / variance.sum(dim=-1).sqrt()).item()
                if not math.isfinite(value):
                    raise CoverageError("invalid discrepancy")
                scores.append({"start": begin, "end": end, "score": value})
        return scores


def score_rows(rows, detector, calibrating):
    for row in rows:
        if calibrating and (row.get("split") != "calibration" or row.get("arm", "human") != "human"):
            raise ValueError("Holdout calibration requires untouched human calibration submissions.")
        if not calibrating and row.get("split") != "locked":
            raise ValueError("Transfer evaluation requires frozen locked outputs.")
        doc = validate_source(row["text"])
        value, band = None, row["band"]
        if doc.words >= 150:
            try:
                value = max(part["score"] for part in detector.score(doc.text))
            except CoverageError:
                pass
        yield {**{key: row.get(key) for key in ("id", "arm", "genre", "band", "split")},
               "hash": digest(doc.text), "criterion": value, "profile": band}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("calibrate", "evaluate"))
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--thresholds", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    if args.mode == "evaluate" and not args.thresholds:
        parser.error("Specify --thresholds from a separate human calibration run.")
    payload = args.input.read_bytes()
    rows = [json.loads(line) for line in payload.splitlines() if line.strip()]
    if not rows:
        parser.error("The dataset is empty.")
    manifest = {"code": CODE_REVISION, "model": MODEL, "model_revision": WEIGHT_REVISION, "device": args.device}
    detector = FastDetectGPT(args.device)
    results = list(score_rows(rows, detector, args.mode == "calibrate"))
    output = {"manifest": manifest, "input_sha256": hashlib.sha256(payload).hexdigest()}
    if args.mode == "calibrate":
        bands = defaultdict(list)
        for row in results:
            if row["criterion"] is not None:
                bands[row["profile"]].append(row["criterion"])
        output["thresholds"] = {band: sorted(scores)[len(scores) - math.floor(len(scores) * 0.05) - 1]
                                for band, scores in bands.items() if len(scores) >= 100}
        output["human_counts"] = {band: len(scores) for band, scores in bands.items()}
    else:
        calibration = json.loads(args.thresholds.read_text())
        if calibration["manifest"] != manifest:
            raise ValueError("Holdout inference does not match its calibration.")
        for row in results:
            threshold = calibration["thresholds"].get(row["profile"])
            row["threshold"] = threshold
            row["status"] = "inconclusive" if row["criterion"] is None or threshold is None else (
                "pass" if row["criterion"] <= threshold else "fail")
        output["results"] = results
        output["calibration_input_sha256"] = calibration["input_sha256"]
        by_arm = defaultdict(list)
        for row in results:
            by_arm[row["arm"]].append(row)
        output["by_arm"] = {
            arm: {status: sum(row["status"] == status for row in items)
                  for status in ("pass", "fail", "inconclusive")}
            for arm, items in by_arm.items()
        }
        original = {row["id"]: row["status"] for row in by_arm["original"]}
        pairs = [(original[row["id"]], row["status"]) for row in by_arm["evolution"]
                 if row["id"] in original and "inconclusive" not in (original[row["id"]], row["status"])]
        output["paired_evolution_vs_original"] = {
            "scored_pairs": len(pairs), "fail_to_pass": pairs.count(("fail", "pass")),
            "pass_to_fail": pairs.count(("pass", "fail")),
        }
    with args.output.open("x", encoding="utf-8") as file:
        json.dump(output, file, indent=2)


if __name__ == "__main__":
    main()
