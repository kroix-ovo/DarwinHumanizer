# DarwinHumanizer

Darwin Writing Studio searches three populations of structurally different rewrites. The source checklist and an independent final review gate correctness. GPTTrace gives search feedback and Binoculars verifies qualifying finalists. Every score in the downloaded run report refers to the hash and character ranges of the text actually scored.

## Start locally

Requires Python 3.12. Start one web process. SQLite stores runs locally for up to 24 hours, and the interface can delete an individual run.

```sh
python -m venv .venv
.venv/bin/pip install -r requirements-dev.txt
.venv/bin/python -m darwinwrite.detectors
.venv/bin/uvicorn darwinwrite.web:app --port 3000 --no-access-log
```

Open the studio at port 3000 and choose **Try the example** for a scripted baseball walkthrough. With the pinned Ettin artifact installed, the walkthrough reports real Ettin scores. It rejects the draft that narrows choice reaction time to decision time and marks the returned short draft inconclusive.

Set `OPENAI_API_KEY` in the server environment to enable custom runs. The editor asks for consent before it sends editable prose, the source needed for semantic review, or the optional writing sample to the Responses API. The model snapshot is recorded in the run report. Use a private instance of the app for real documents. The UI uses server-rendered Jinja and a small local polling script with no browser-side framework or CDN dependency.

Supported inputs include English plain text, `.txt`, and `.md`. The upload limit is 128 KiB and the editable prose limit is 2,400 words. Markdown code, math, link and citation targets, structural markup, and unfamiliar constructs are protected. Editable regions may include ordinary paragraphs and simple list or quote lines. Search defaults to 120 seconds, five generations, 30 drafts, and $0.30 of estimated Responses API spend. Model and detector timing appear separately in the report. Review and detector scoring apply to the returned version. Any subsequent edit requires a new run for updated evidence.

## Qualify the two-detector profile

Install [requirements-gpu.txt](requirements-gpu.txt) on a private GPU host with a CUDA runtime compatible with Torch 2.8. Both pinned Falcon models stay warm on the same BF16-capable GPU. Provision a 48 GB GPU for qualification. Peak memory and timing still need to be measured on that host.

```sh
.venv/bin/pip install -r requirements-gpu.txt
.venv/bin/uvicorn darwinwrite.gpu_worker:app --host 127.0.0.1 --port 8100 --no-access-log
```

Configure the web process with `DARWINWRITE_BINOCULARS_URL=http://127.0.0.1:8100` for a co-located worker or a private tunnel. The worker receives the exact draft text, so keep its endpoint private. Set `DARWINWRITE_GPU_USD_PER_HOUR` to estimate active inference cost from measured GPU worker time. Pinning details are in [detectors.py](darwinwrite/detectors.py), including artifact hashes, the score window policy, and the single-window Binoculars low-FPR threshold. GPU code implements the upstream score formula and requires a parity check against the pinned upstream implementation before release.

Pass a generated calibration file as `DARWINWRITE_CALIBRATION`. Run calibration with the same detector artifacts, precision and runtime used for serving. A pass requires fidelity and two passing scores for a qualified profile. Very short prose, incompatible window profiles, incomplete coverage, or a detector failure receive their own reported outcomes. Development installations can display available raw scores before calibration.

## Essay benchmark

The benchmark CLI prepares 1,200 distinct briefs across 12 topic families, four genres, and three length bands, with separate development, calibration, and locked groups. A pilot uses 120 briefs. The locked split uses two generator snapshots absent from the other splits. Use the pilot and development failures to improve search and fidelity review, then freeze behavior before evaluating the locked split.

Supply untouched human writing as JSONL with `id`, `topic`, `genre`, `band`, `split`, and `text`. Use independent, licensed or consented examples. The evaluation pairs available human pieces by genre and length band and prefers topic and word-count matches. Reserve at least 100 eligible human examples per detector profile for calibration.

```sh
.venv/bin/python -m darwinwrite.benchmark briefs data/pilot-briefs.jsonl --count 120
.venv/bin/python -m darwinwrite.benchmark briefs data/briefs.jsonl
.venv/bin/python -m darwinwrite.benchmark generate data/briefs.jsonl data/locked-essays.jsonl \
  --split locked --max-model-spend 10
.venv/bin/python -m darwinwrite.benchmark score data/human.jsonl data/human-calibration-scores.jsonl \
  --split calibration
.venv/bin/python -m darwinwrite.benchmark calibrate data/human-calibration-scores.jsonl data/calibration.json
DARWINWRITE_CALIBRATION=data/calibration.json .venv/bin/python -m darwinwrite.benchmark evaluate \
  data/locked-essays.jsonl data/locked-results.jsonl --human data/human.jsonl \
  --split locked --limit 12 --max-model-spend 15
.venv/bin/python -m darwinwrite.benchmark summarize data/locked-results.jsonl
.venv/bin/python -m darwinwrite.benchmark blind data/locked-results.jsonl data/blinded.jsonl data/blind-key.jsonl
```

The report compares originals, one-shot rewrites, evolutionary rewrites and matched human writing. Two additional fixed-budget arms test detector-informed versus quality-only parent selection. The summary includes paired changes in detector pass rate. Repeat on slices by genre, length, and generator family. Share the blinded export for preference ratings. For fidelity rating, join the source text from the key by review ID and omit the arm label. Adjudicate major fidelity errors and record one consensus record per item with `review_id`, optional `preference` on a 1–5 scale, and optional Boolean `major_fidelity_error`. Run `benchmark review-summary RESPONSES KEY` to compute ratings and error rates by arm.

Use the separate holdout CLI after freezing the locked text. Prepare a human calibration-only JSONL file in the same format and run the holdout with the GPU dependencies. Fast-DetectGPT uses a separately pinned GPT-Neo-2.7B model and its output never enters search.

```sh
.venv/bin/python -m darwinwrite.holdout calibrate data/human-calibration.jsonl data/holdout-thresholds.json
.venv/bin/python -m darwinwrite.holdout evaluate data/locked-results.jsonl data/holdout.json \
  --thresholds data/holdout-thresholds.json
.venv/bin/python -m pytest -q
```
