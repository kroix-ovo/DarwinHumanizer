"""Prepare, generate, calibrate and evaluate versioned essay cohorts."""
import argparse
import asyncio
import hashlib
import json
import math
import random
import statistics
from collections import Counter, defaultdict
from pathlib import Path

from .detectors import BINOCULARS_CUTOFF, POLICY_REVISION, WINDOW_POLICY, Detectors, runtime_versions
from .document import validate_source
from .models import BENCH_MODELS, Budget, Essay, ResponsesProvider
from .search import Options, Search

FACTS = {
    "sports science": ("Hick’s law and batting", [
        "Reaction time generally rises as uncertainty about the stimulus and response rises.",
        "Choice reaction time runs from stimulus onset to response initiation when alternatives exist.",
        "An unpredictable pitch can increase response time; this is a tendency, not a guarantee."]),
    "history": ("Early movable-type printing", [
        "Movable type uses reusable individual characters.",
        "Movable type existed in East Asia before Gutenberg’s fifteenth-century European system.",
        "Readership also depended on factors such as distribution and literacy."]),
    "mechanical engineering": ("A simple lever", [
        "Turning effect depends on the force and its perpendicular distance from the pivot.",
        "A longer effort arm can reduce the force required for a given load.",
        "An ideal lever trades force for distance; it does not create energy."]),
    "visual arts": ("Atmospheric perspective", [
        "Artists can suggest distance through reduced contrast and detail.",
        "Distant objects often appear bluer in clear daylight, but atmospheric conditions affect color.",
        "Atmospheric perspective can work alongside linear perspective."]),
    "economics": ("Opportunity cost", [
        "Opportunity cost concerns the value of the next-best forgone alternative.",
        "Money and time can both enter the comparison.",
        "A sunk cost has already been incurred and normally should not determine a forward-looking choice."]),
    "everyday science": ("Reducing heat loss at home", [
        "Insulation slows heat transfer through a surface.",
        "Air sealing limits unwanted airflow through gaps.",
        "Ventilation has a distinct role and should be considered when reducing leaks."]),
    "ecology": ("Pollination in gardens", [
        "Pollination transfers pollen to a receptive part of a plant.",
        "Some plants rely on insects and others use wind or other mechanisms.",
        "A visit from an insect does not by itself guarantee successful fertilization."]),
    "computing": ("Caching in software", [
        "A cache stores previously computed or fetched results for reuse.",
        "Caching can reduce latency when requested data is present.",
        "Invalidation or expiration can be necessary to keep answers current."]),
    "mathematics": ("A misleading average", [
        "The arithmetic mean divides the sum by the number of observations.",
        "The median is the middle value or the mean of the two middle values after sorting.",
        "For 2, 3, 4, 5 and 26, the mean is 8 and the median is 4."]),
    "language": ("Register and audience", [
        "Register concerns language choices appropriate to a particular situation.",
        "The same speaker may use different registers in different contexts.",
        "Formality is one dimension of register and does not measure intelligence."]),
    "local government": ("A hypothetical bus schedule", [
        "The example route leaves every 20 minutes from 7 a.m. to 9 a.m.",
        "A second hypothetical route leaves every 30 minutes.",
        "Frequency and journey duration describe different properties of a service."]),
    "music": ("Tempo and meter", [
        "Tempo is the rate of the beat.",
        "Meter organizes beats into recurring patterns of accents.",
        "Two passages can share a tempo while differing in meter."]),
}
GENRES = ("plain-language explainer", "opinion column", "instructional note", "technical overview")
BANDS = {"short": (80, 140), "medium": (230, 620), "long": (900, 1350)}
FRAMINGS = (
    "explain the central distinction", "start with the practical consequence", "address a common confusion",
    "lead with a concrete scenario", "contrast two applications", "explain what drives the result",
    "answer an audience question", "emphasize what can and cannot be concluded", "unpack one term at a time",
    "focus on a change over time",
)
AUDIENCES = ("curious newcomer", "first-year student", "practitioner outside the field", "community reader", "peer reviewer")
GENERATORS = list(BENCH_MODELS)


def brief_rows(count=1200):
    if not 1 <= count <= 1200:
        raise ValueError("Generate between 1 and 1,200 distinct brief combinations.")
    rng = random.Random(302)
    combinations = [(topic, genre, band) for topic in FACTS for genre in GENRES for band in BANDS]
    split_counts = {"development": round(count * 0.4), "calibration": round(count * 0.3)}
    split_counts["locked"] = count - sum(split_counts.values())
    groups = {"development": range(0, 20), "calibration": range(20, 35), "locked": range(35, 50)}
    for split, quota in split_counts.items():
        assignments = []
        while len(assignments) < quota:
            block = combinations.copy()
            rng.shuffle(block)
            assignments.extend(block)
        templates = list(groups[split])
        used = defaultdict(int)
        orders = {}
        for index, (topic, genre, band) in enumerate(assignments[:quota]):
            key = topic, genre, band
            if key not in orders:
                orders[key] = rng.sample(templates, len(templates))
            template = orders[key][used[key]]
            used[key] += 1
            title, facts = FACTS[topic]
            if split == "development":
                model = GENERATORS[index % 2]
            elif split == "calibration":
                model = GENERATORS[(index + 1) % 2]
            else:
                model = GENERATORS[index % len(GENERATORS)]
            identity = f"{split}-{index + 1:04}"
            yield {"id": identity, "topic": topic, "title": title, "genre": genre, "band": band, "split": split,
                   "template_family": f"framing-{template:02}", "audience": AUDIENCES[template // 10],
                   "framing": FRAMINGS[template % 10], "word_range": BANDS[band], "facts": facts,
                   "generator": model}


def read_rows(path):
    with Path(path).open(encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def write_rows(path, rows):
    with Path(path).open("x", encoding="utf-8") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")
            file.flush()


def selection(rows, args):
    return [row for row in rows if row["split"] == args.split][:args.limit]


async def generate(rows, file, max_spend):
    budget = Budget(seconds=4 * 60 * 60, spend=max_spend)
    for row in rows:
        doc = None
        for attempt in range(2):
            payload = {key: row[key] for key in ("title", "genre", "audience", "framing", "word_range", "facts")}
            if attempt:
                payload["length_feedback"] = f"The previous draft had {doc.words} words; stay inside the given range."
            essay = await ResponsesProvider(row["generator"]).ask("essay", payload, Essay, budget, final=True, max_tokens=5000)
            doc = validate_source(essay.text.strip())
            if row["word_range"][0] <= doc.words <= row["word_range"][1]:
                break
        file.write(json.dumps(row | {"text": doc.text, "editable_words": doc.words,
                                     "within_length_band": row["word_range"][0] <= doc.words <= row["word_range"][1]},
                              ensure_ascii=False) + "\n")
        file.flush()
    return budget.spent


async def raw_scores(detectors, text):
    doc = validate_source(text)
    names = ("ettin", "binoculars")
    results = await asyncio.gather(*(detectors.score(name, text, doc.words, 90) for name in names))
    return dict(zip(names, results, strict=True))


async def score_dataset(rows, file):
    detectors = Detectors()
    for row in rows:
        scores = await raw_scores(detectors, row["text"])
        file.write(json.dumps({"id": row["id"], "split": row["split"], "scores": scores}) + "\n")
        file.flush()


def wilson_interval(successes, total):
    if not total:
        return None
    p = successes / total
    z = 1.959963984540054
    scale = 1 + z * z / total
    middle = (p + z * z / (2 * total)) / scale
    radius = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / scale
    return [max(0, middle - radius), min(1, middle + radius)]


def calibrate(rows):
    bands = defaultdict(list)
    if any(row["split"] != "calibration" for row in rows):
        raise ValueError("Threshold fitting accepts only the human calibration split.")
    for row in rows:
        ettin, bino = (row["scores"][name] for name in ("ettin", "binoculars"))
        if (ettin["score"] is not None and bino["score"] is not None and
                ettin["profile"] == bino["profile"] and
                "inconclusive_short" not in (ettin["status"], bino["status"])):
            bands[ettin["profile"]].append((ettin["score"], bino["score"]))
    profiles, stats = {}, {}
    for band, pairs in sorted(bands.items()):
        n = len(pairs)
        a = sorted(x for x, _ in pairs)
        b = sorted(y for _, y in pairs)
        budget = math.floor(n * 0.025)
        ettin_cutoff = a[n - budget - 1]
        bino_cutoff = BINOCULARS_CUTOFF if band == "single" else b[budget]
        flags = sum(x > ettin_cutoff or y < bino_cutoff for x, y in pairs)
        rate = flags / n
        stats[band] = {"human_count": n, "false_flags": flags, "false_flag_rate": rate,
                       "interval95": wilson_interval(flags, n)}
        if n >= 100 and rate <= 0.05:
            profiles[band] = {"ettin": ettin_cutoff, "binoculars": bino_cutoff}
    fingerprint = hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()
    return {"detector_revision": POLICY_REVISION, "window_policy": WINDOW_POLICY,
            "ettin_runtime": runtime_versions(), "calibration_id": fingerprint, "profiles": profiles,
            "calibration_stats": stats}


def save_arm(file, row, arm, text, scores, result=None):
    run_metrics = {}
    if result:
        run_metrics = {"latency": result["duration"], "cost": result["usage"]["estimated_model_spend"],
                       "detector_seconds": result["usage"]["detector_seconds"],
                       "gpu_compute_seconds": result["usage"]["gpu_compute_seconds"],
                       "estimated_gpu_spend": result["usage"]["estimated_gpu_spend"],
                       "outcome": result["outcome"], "valid_rewrite": result["winner_id"] is not None}
    file.write(json.dumps({"id": row["id"], "matched_id": row.get("matched_id"),
                          "topic": row["topic"], "band": row["band"], "genre": row["genre"],
                          "generator": row.get("generator"), "arm": arm, "text": text, "scores": scores,
                          "split": row["split"], **run_metrics}, ensure_ascii=False) + "\n")
    file.flush()


def match_humans(essays, humans):
    available = defaultdict(list)
    for human in humans:
        available[human["genre"], human["band"]].append(human)
    matches = []
    for essay in essays:
        pool = available[essay["genre"], essay["band"]]
        if not pool:
            continue
        length = len(essay["text"].split())
        match = min(pool, key=lambda human: (human["topic"] != essay["topic"],
                                             abs(len(human["text"].split()) - length), human["id"]))
        pool.remove(match)
        matches.append(match | {"matched_id": essay["id"]})
    return matches


async def evaluate(rows, humans, args, file):
    detectors = Detectors()
    provider = ResponsesProvider()
    rows = [row for row in rows if row.get("within_length_band", True)]
    humans = match_humans(rows, humans)
    if len(humans) != len(rows) or not rows:
        raise ValueError(f'Matched {len(humans)} human pieces to {len(rows)} usable AI drafts. Supply one per genre and length band.')
    spent = 0
    for row in rows:
        save_arm(file, row, "original", row["text"], await raw_scores(detectors, row["text"]))
        for arm, config in (
            ("one_shot", Options(generations=1, candidates=1, one_shot=True)),
            ("evolution", Options()),
            ("ablation_detector", Options(early_stop=False)),
            ("ablation_quality", Options(early_stop=False, detector_selection=False)),
        ):
            if spent + config.spend > args.max_model_spend:
                raise ValueError(f"Evaluation reached its model budget after ${spent:.4f} in estimated spend.")
            result = await Search(provider, detectors, config).run(row["text"])
            spent += result["usage"]["estimated_model_spend"]
            if result["stop_reason"] == "preflight_error":
                raise ValueError(result["message"])
            save_arm(file, row, arm, result["text"], result["after"], result)
    for row in humans:
        save_arm(file, row, "human", row["text"], await raw_scores(detectors, row["text"]))
    return spent


def percentile(values, q):
    return sorted(values)[max(0, math.ceil(len(values) * q) - 1)] if values else None


def summarize(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["arm"]].append(row)
    result = {}
    for arm, examples in groups.items():
        statuses = {name: Counter(row["scores"].get(name, {}).get("status", "unscored") for row in examples)
                    for name in ("ettin", "binoculars")}
        dual = sum(all(row["scores"].get(name, {}).get("status") == "pass" for name in statuses)
                   and row["scores"].get("ettin", {}).get("profile") == row["scores"].get("binoculars", {}).get("profile")
                   for row in examples)
        latencies = [row["latency"] for row in examples if "latency" in row]
        costs = [row["cost"] for row in examples if "cost" in row]
        gpu_costs = [row["estimated_gpu_spend"] for row in examples if row.get("estimated_gpu_spend") is not None]
        result[arm] = {"count": len(examples), "statuses": statuses, "dual_pass_rate": dual / len(examples),
                       "dual_pass_interval95": wilson_interval(dual, len(examples)),
                       "valid_rewrites": sum(row.get("valid_rewrite", False) for row in examples) if latencies else None,
                       "p50_seconds": percentile(latencies, 0.5), "p95_seconds": percentile(latencies, 0.95),
                       "mean_model_cost": statistics.mean(costs) if costs else None,
                       "mean_gpu_cost": statistics.mean(gpu_costs) if gpu_costs else None}
    def qualifies(row):
        a, b = (row["scores"].get(name, {}) for name in ("ettin", "binoculars"))
        return a.get("status") == b.get("status") == "pass" and a.get("profile") == b.get("profile")

    def paired_delta(before, after):
        reference = {row["id"]: row for row in groups[before]}
        values = [int(qualifies(row)) - int(qualifies(reference[row["id"]])) for row in groups[after]
                  if row["id"] in reference]
        if not values:
            return None
        rng = random.Random(307)
        bootstrap = [statistics.mean(rng.choices(values, k=len(values))) for _ in range(2000)]
        return {"pairs": len(values), "pass_rate_delta": statistics.mean(values),
                "interval95": [percentile(bootstrap, 0.025), percentile(bootstrap, 0.975)]}

    return {"arms": result, "paired": {"evolution_vs_one_shot": paired_delta("one_shot", "evolution"),
                                       "detector_selection_vs_quality": paired_delta("ablation_quality", "ablation_detector")}}


def blind_rows(rows):
    rng = random.Random(513)
    source = {row["id"]: row["text"] for row in rows if row["arm"] == "original"}
    groups = defaultdict(list)
    for row in rows:
        if row["arm"] in {"original", "one_shot", "evolution", "human"}:
            groups[(row["genre"], row["band"])].append(row)
    blinded, key = [], []
    for group in groups.values():
        rng.shuffle(group)
        for row in group:
            identity = f"review-{rng.getrandbits(80):020x}"
            blinded.append({"review_id": identity, "genre": row["genre"], "band": row["band"],
                            "text": row["text"], "reference_available": row["arm"] != "human"})
            key.append({"review_id": identity, "arm": row["arm"], "id": row["id"], "source": source.get(row["id"])})
    rng.shuffle(blinded)
    return blinded, key


def review_summary(responses, key):
    indexed = {row["review_id"]: row["arm"] for row in key}
    grouped = defaultdict(list)
    for response in responses:
        grouped[indexed[response["review_id"]]].append(response)
    summary = {}
    for arm, rows in grouped.items():
        preference = [row["preference"] for row in rows if row.get("preference") is not None]
        fidelity = [row["major_fidelity_error"] for row in rows if row.get("major_fidelity_error") is not None]
        errors = sum(fidelity)
        summary[arm] = {"preference_ratings": len(preference),
                        "mean_preference": statistics.mean(preference) if preference else None,
                        "fidelity_reviews": len(fidelity),
                        "major_error_rate": errors / len(fidelity) if fidelity else None,
                        "major_error_interval95": wilson_interval(errors, len(fidelity))}
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("briefs")
    p.add_argument("output")
    p.add_argument("--count", type=int, default=1200)
    for command in ("generate", "score", "evaluate"):
        p = sub.add_parser(command)
        p.add_argument("input")
        p.add_argument("output")
        p.add_argument("--split", choices=("development", "calibration", "locked"), required=True)
        p.add_argument("--limit", type=int)
        if command != "score":
            p.add_argument("--max-model-spend", type=float, required=True)
        if command == "evaluate":
            p.add_argument("--human", required=True)
    p = sub.add_parser("calibrate")
    p.add_argument("input")
    p.add_argument("output")
    p = sub.add_parser("summarize")
    p.add_argument("input")
    p = sub.add_parser("blind")
    p.add_argument("input")
    p.add_argument("output")
    p.add_argument("key")
    p = sub.add_parser("review-summary")
    p.add_argument("responses")
    p.add_argument("key")
    args = parser.parse_args()
    if args.command == "briefs":
        write_rows(args.output, brief_rows(args.count))
    elif args.command == "calibrate":
        configuration = calibrate(read_rows(args.input))
        with Path(args.output).open("x", encoding="utf-8") as file:
            json.dump(configuration, file, indent=2)
    elif args.command == "summarize":
        print(json.dumps(summarize(read_rows(args.input)), indent=2))
    elif args.command == "blind":
        rows, key = blind_rows(read_rows(args.input))
        write_rows(args.output, rows)
        write_rows(args.key, key)
    elif args.command == "review-summary":
        print(json.dumps(review_summary(read_rows(args.responses), read_rows(args.key)), indent=2))
    else:
        import os
        if args.command in {"generate", "evaluate"} and not os.environ.get("OPENAI_API_KEY"):
            parser.error("Set OPENAI_API_KEY before generating or evaluating essays.")
        rows = selection(read_rows(args.input), args)
        if not rows:
            parser.error("No cases in the selected split.")
        with Path(args.output).open("x", encoding="utf-8") as file:
            if args.command == "generate":
                print(f'Estimated model spend: ${asyncio.run(generate(rows, file, args.max_model_spend)):.4f}')
            elif args.command == "score":
                asyncio.run(score_dataset(rows, file))
            else:
                humans = [row for row in read_rows(args.human) if row["split"] == args.split]
                if not humans:
                    parser.error("The selected split has no untouched human writing.")
                print(f'Estimated model spend: ${asyncio.run(evaluate(rows, humans, args, file)):.4f}')


if __name__ == "__main__":
    main()
