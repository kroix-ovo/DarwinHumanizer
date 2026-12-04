from pathlib import Path

import pytest

from darwinwrite.detectors import BINOCULARS_CUTOFF, Ettin, detector_result, windows


def test_windows_cover_long_sentence_and_exact_characters():
    text = "A test. A second sentence. Then there is a very long sentence indeed. Final."
    chunks = windows(text, len, limit=17)
    assert chunks[0][0] == 0 and chunks[-1][1] == len(text)
    assert all(end - start <= 17 for start, end in chunks)
    assert all(b[0] <= a[1] < b[1] for a, b in zip(chunks, chunks[1:]))


def test_aggregate_directions_and_coverage():
    text = "a" * 100
    slices = [{"start": 0, "end": 60, "score": 0.9}, {"start": 50, "end": 100, "score": 0.2}]
    a = detector_result("ettin", text, slices, words=220, thresholds={"multi_150_800": 0.9})
    b = detector_result("binoculars", text, slices, words=220, thresholds={"multi_150_800": BINOCULARS_CUTOFF})
    assert (a["score"], a["status"]) == (0.9, "pass")
    assert (b["score"], b["status"]) == (0.2, "fail")
    assert detector_result("ettin", text, slices, words=149)["status"] == "inconclusive_short"
    assert detector_result("ettin", text, slices, words=220)["status"] == "inconclusive"
    assert detector_result("ettin", text, slices[1:], words=220)["status"] != "pass"


def test_binoculars_threshold_equality():
    text = "x"
    result = detector_result("binoculars", text, [{"start": 0, "end": 1, "score": BINOCULARS_CUTOFF}],
                             words=200, thresholds={"single": BINOCULARS_CUTOFF})
    assert result["status"] == "pass"


def test_real_ettin_matches_pinned_upstream_reference():
    root = Path("data/ettin")
    if not (root / "onnx/model_quantized.onnx").exists():
        pytest.skip("Run `python -m darwinwrite.detectors` to fetch the pinned model.")
    import numpy as np

    model = Ettin(root)
    text = "The measurement begins with the cue and ends when the batter starts moving."
    scored = model.score(text)
    ids = model.tokenizer.encode(model.normalize(text)).ids
    input_ids = np.array([ids], dtype=np.int64)
    feeds = {item.name: np.ones_like(input_ids) if "mask" in item.name else input_ids
             for item in model.session.get_inputs()}
    human, ai = model.session.run(None, feeds)[0][0]
    expected = 1 / (1 + np.exp(-(ai - human)))
    assert scored == [{"start": 0, "end": len(text), "score": pytest.approx(expected)}]
