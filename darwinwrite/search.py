"""Three-population search with independent fidelity, quality and detector gates."""
import asyncio
import difflib
import random
import re
import time
from dataclasses import asdict, dataclass, field

from .detectors import detector_result
from .document import WORDS, digest, validate_source, word_count
from .models import CANDIDATE_CONTEXT, Budget, BudgetStop, Checklist, PROMPT_REVISION, ProviderError, Review, Rewrite, Voice

STRATEGIES = {
    "Example-first": ("lead with the existing example", "put the example before the definition and connect them",
                      "open on the concrete situation and unfold the general point"),
    "Cause-first": ("organize cause, mechanism, and effect", "lead with the key dependency and explain it",
                    "rebuild the explanation from the outcome back to its cause"),
    "Targeted edits": ("preserve claim order and tighten the transitions", "revise the definition and its transition",
                       "keep the original order and improve paragraph flow"),
}
DIFF_TOKEN = re.compile(r"\w+|[^\w\s]+|\s+")


def diff_view(source, winner):
    before, after = source.splitlines(keepends=True), winner.splitlines(keepends=True)
    rows = []
    for tag, i, j, k, end in difflib.SequenceMatcher(None, before, after, autojunk=False).get_opcodes():
        previous, revised = "".join(before[i:j]), "".join(after[k:end])
        a, b = DIFF_TOKEN.findall(previous), DIFF_TOKEN.findall(revised)
        left, right = [], []
        for operation, p, q, r, s in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
            if p != q:
                left.append({"text": "".join(a[p:q]), "changed": operation != "equal"})
            if r != s:
                right.append({"text": "".join(b[r:s]), "changed": operation != "equal"})
        rows.append({"kind": tag, "before": previous, "after": revised, "left": left, "right": right})
    return rows


def passage_map(document):
    return {region.id: region.text for region in document.regions} | {"document": document.text}


def evidence(block, excerpt, passages):
    return bool(excerpt and block in passages and excerpt in passages[block])


def trigrams(text):
    words = [m.group().casefold() for m in WORDS.finditer(text)]
    return set(zip(words, words[1:], words[2:]))


def similar(first, second):
    if first.claim_order != second.claim_order:
        return False
    a, b = trigrams(first.text), trigrams(second.text)
    return bool(a | b) and len(a & b) / len(a | b) >= 0.85


@dataclass
class Candidate:
    id: str
    generation: int
    population: str
    slot: int
    mutation: str
    seed: int
    parent_id: str | None
    restart_seed: bool = False
    text: str = ""
    hash: str = ""
    edits: dict = field(default_factory=dict)
    edited_blocks: list = field(default_factory=list)
    claim_order: list = field(default_factory=list)
    review_revision: int = 0
    final_revision: int = 0
    findings: list = field(default_factory=list)
    final_findings: list = field(default_factory=list)
    clarity: int | None = None
    voice: int | None = None
    quality: float = 0
    detectors: dict = field(default_factory=dict)
    status: str = "generated"
    reason: str = ""
    selected: bool = False
    seconds: float = 0


@dataclass(frozen=True)
class Options:
    seconds: int = 120
    generations: int = 5
    candidates: int = 30
    spend: float = 0.30
    seed: int = 42
    detector_selection: bool = True
    early_stop: bool = True
    one_shot: bool = False


class Search:
    def __init__(self, provider, detectors, options=Options(), progress=None, cancelled=None):
        self.provider = provider
        self.detectors = detectors
        self.options = options
        self.budget = Budget(options.seconds, options.spend)
        self.progress = progress or (lambda _: None)
        self.cancelled = cancelled or asyncio.Event()
        self.random = random.Random(options.seed)
        self.history = []
        self.counterexamples = []
        self.revision = 1
        self.seen = set()
        self.score_cache = {}
        self.detector_seconds = {"ettin": 0.0, "binoculars": 0.0}
        self.gpu_seconds = []
        self.baseline = {}
        self.voice = None
        self.checklist = []
        self.generation = 0

    def check(self, final=False):
        if self.cancelled.is_set():
            raise BudgetStop("cancelled")
        self.budget.check(final)

    def has_model_budget(self, final=False):
        return self.budget.spent < (self.budget.limit if final else self.budget.search_limit)

    async def model(self, operation, payload, schema, *, final=False, max_tokens=2400):
        self.check(final)
        return await self.provider.ask(operation, payload, schema, self.budget, final=final, max_tokens=max_tokens)

    def emit(self, stage):
        self.progress({"stage": stage, "generation": self.generation, "candidates": len(self.history),
                       "valid_candidates": sum(c.status == "valid" for c in self.history)})

    async def score(self, name, doc, *, final=False):
        short = self.source.words < 150 or doc.words < 150
        words = min(doc.words, 149) if short else doc.words
        cache_key = (name, digest(doc.text))
        if cache_key in self.score_cache:
            return self.score_cache[cache_key]
        seconds = min(20, self.budget.remaining(final))
        if self.cancelled.is_set():
            return detector_result(name, doc.text, words=words, error="Run cancelled.")
        result = await self.detectors.score(name, doc.text, words, seconds)
        self.detector_seconds[name] += result["seconds"]
        if result.get("gpu_compute_seconds") is not None:
            self.gpu_seconds.append(result["gpu_compute_seconds"])
        if result["hash"] != cache_key[1]:
            result = detector_result(name, doc.text, words=words, error="Detector scored another input.")
        if result["status"] != "unavailable":
            self.score_cache[cache_key] = result
        return result

    async def prepare(self, sample, requirements):
        self.emit("building_checklist")
        payload = {"source": self.source.text, "blocks": passage_map(self.source), "user_requirements": requirements}
        checklist = await self.model("checklist", payload, Checklist, max_tokens=6000)
        if checklist.conflict:
            raise ValueError(checklist.conflict)
        self.source_passages = passage_map(self.source) | {"user": requirements}
        if not checklist.items:
            raise ProviderError("The reviewer did not identify any source requirements.")
        for index, item in enumerate(checklist.items, 1):
            if not evidence(item.block, item.excerpt, self.source_passages) or not item.requirement.strip():
                raise ProviderError("The source checklist contains evidence that could not be verified.")
            self.checklist.append(item.model_dump() | {"id": f"c{index}"})
        if requirements and not any(item["block"] == "user" for item in self.checklist):
            self.checklist.append({"kind": "requirement", "block": "user", "excerpt": requirements,
                                   "requirement": requirements, "id": f"c{len(self.checklist) + 1}"})
        if sample and word_count(sample) >= 60:
            self.voice = (await self.model("voice", {"sample": sample}, Voice, max_tokens=500)).model_dump()

    async def generate(self, candidate, parent):
        started = time.monotonic()
        token = CANDIDATE_CONTEXT.set(candidate.id)
        try:
            payload = {"source_blocks": self.source.masked(), "parent_blocks": parent.edits if parent else None,
                       "nested": [r.id for r in self.source.regions if r.nested], "checklist": self.checklist,
                       "voice": self.voice, "strategy": candidate.population, "mutation": candidate.mutation,
                       "seed": candidate.seed, "slot": candidate.slot}
            output = await self.model("rewrite", payload, Rewrite,
                                      max_tokens=min(8000, 650 + 3 * self.source.words))
            edits = {edit.block: edit.text for edit in output.edits}
            if len(output.edits) != len(edits):
                raise ValueError("Candidate repeated an editable block.")
            rendered = self.source.render(edits)
            if rendered.words > 2400:
                raise ValueError("Candidate exceeds the editable word limit.")
            candidate.text, candidate.hash, candidate.edits = rendered.text, digest(rendered.text), edits
            candidate.edited_blocks = [r.id for r in self.source.regions if edits[r.id] != r.masked]
            candidate.claim_order = [item_id for item_id in dict.fromkeys(output.claim_order)
                                     if any(item_id == item["id"] for item in self.checklist)]
            if candidate.hash in self.seen:
                candidate.status, candidate.reason = "duplicate", "Rendered text has already been seen."
                return
            self.seen.add(candidate.hash)
            await self.review(candidate, rendered)
            if candidate.status == "valid" and self.options.detector_selection:
                candidate.detectors["ettin"] = await self.score("ettin", rendered)
        except BudgetStop as exc:
            candidate.status, candidate.reason = "interrupted", str(exc)
            return exc
        except (ValueError, ProviderError) as exc:
            candidate.status, candidate.reason = "rejected", str(exc)
        finally:
            CANDIDATE_CONTEXT.reset(token)
            candidate.seconds += time.monotonic() - started

    async def review(self, candidate, doc=None, *, finalist=False, reserve=False):
        doc = doc or validate_source(candidate.text)
        draft_blocks = passage_map(doc)
        payload = {"source_blocks": self.source_passages, "draft_blocks": draft_blocks,
                   "checklist": list(self.checklist), "voice": self.voice}
        token = CANDIDATE_CONTEXT.set(candidate.id)
        try:
            response = await self.model("final_review" if finalist else "review", payload, Review,
                                        final=reserve, max_tokens=min(12000, 800 + 210 * len(self.checklist)))
        finally:
            CANDIDATE_CONTEXT.reset(token)
        expected = {item["id"] for item in self.checklist}
        actual = [finding.item_id for finding in response.findings if finding.item_id != "extra"]
        if len(actual) != len(expected) or set(actual) != expected:
            raise ProviderError("Semantic review did not cover every checklist item exactly once.")
        findings = [item.model_dump() for item in response.findings]
        for finding in findings:
            if finding["verdict"] == "pass":
                continue
            original = evidence(finding["source_block"], finding["source_excerpt"], self.source_passages)
            revised = evidence(finding["draft_block"], finding["draft_excerpt"], draft_blocks)
            if finding["verdict"] == "omission" and not finding["draft_excerpt"]:
                revised = True
            if finding["verdict"] == "addition" and finding["item_id"] == "extra" and not finding["source_excerpt"]:
                original = True
            if not ((original and revised) or finding["verdict"] == "uncertain") or not finding["reason"].strip():
                raise ProviderError("Semantic review did not provide verifiable evidence for a finding.")
        failing = [finding for finding in findings if finding["verdict"] != "pass"]
        if finalist:
            candidate.final_revision = self.revision
            candidate.final_findings = findings
            candidate.review_revision = self.revision
        else:
            candidate.review_revision = self.revision
            candidate.findings = findings
        candidate.clarity = max(1, min(5, response.clarity))
        candidate.voice = max(1, min(5, response.voice)) if self.voice else None
        candidate.quality = (0.7 * candidate.clarity + 0.3 * candidate.voice) if self.voice else candidate.clarity
        candidate.status = "rejected" if failing else "valid"
        candidate.reason = failing[0]["reason"] if failing else ""

    def add_counterexamples(self, candidates):
        known = {(item["item_id"], item["verdict"]) for item in self.counterexamples}
        by_id = {item["id"]: item for item in self.checklist}
        additions = []
        for candidate in candidates:
            for item in candidate.findings + candidate.final_findings:
                key = (item["item_id"], item["verdict"])
                original = by_id.get(item["item_id"])
                if (len(self.counterexamples) >= 8 or key in known or original is None or
                        original["id"].startswith("ce") or item["verdict"] in ("pass", "uncertain")):
                    continue
                known.add(key)
                self.counterexamples.append(item | {"candidate_id": candidate.id})
                additions.append(original | {"id": f"ce{len(self.counterexamples)}",
                                             "requirement": f'{original["requirement"]} Verify this distinction: {item["reason"]}'})
        if additions:
            self.checklist.extend(additions)
            self.revision += 1
        return bool(additions)

    def rank(self, candidate):
        if self.options.detector_selection:
            trace = candidate.detectors.get("ettin", {})
            if trace.get("status") in {"pass", "fail"}:
                return (1, trace["status"] == "pass", trace["threshold"] - trace["score"], candidate.quality)
        return (0, False, 0, candidate.quality)

    def select(self, candidates):
        candidates = sorted((c for c in candidates if c.status == "valid" and c.review_revision == self.revision),
                            key=lambda c: (self.rank(c), c.id), reverse=True)
        if not candidates:
            return []
        elite = candidates[0]
        pool = [c for c in candidates[1:] if not similar(elite, c)]
        elite.selected = True
        if not pool:
            return [elite]
        diverse = max(pool, key=lambda c: (c.claim_order != elite.claim_order, c.quality, c.id))
        diverse.selected = True
        return [elite, diverse]

    async def refresh(self, pool):
        for candidate in pool:
            if candidate.status != "valid" or candidate.review_revision == self.revision:
                continue
            try:
                await self.review(candidate)
            except (ValueError, ProviderError) as exc:
                candidate.status, candidate.reason = "rejected", str(exc)

    async def finalist(self, candidate, *, reserve=False):
        if candidate.final_revision != self.revision:
            try:
                await self.review(candidate, finalist=True, reserve=reserve)
            except (ValueError, ProviderError) as exc:
                candidate.status, candidate.reason = "rejected", str(exc)
                return False
        if candidate.status != "valid":
            return False
        doc = validate_source(candidate.text)
        names = [name for name in ("ettin", "binoculars") if candidate.detectors.get(name, {}).get("status") in
                 (None, "unavailable")]
        results = await asyncio.gather(*(self.score(name, doc, final=reserve) for name in names))
        candidate.detectors.update(zip(names, results, strict=True))
        a, b = (candidate.detectors[name] for name in ("ettin", "binoculars"))
        return a["status"] == b["status"] == "pass" and a["profile"] == b["profile"]

    async def finalize(self, winner, stopped):
        if winner is None and stopped != "cancelled":
            ranked = sorted((c for c in self.history if c.status == "valid"), key=lambda c: (-c.quality, c.id))
            for candidate in ranked:
                try:
                    await self.finalist(candidate, reserve=True)
                except BudgetStop:
                    break
                if candidate.status == "valid" and candidate.final_revision == self.revision:
                    winner = candidate
                    break
                self.add_counterexamples([candidate])
        if winner is None:
            winner = next((c for c in sorted(self.history, key=lambda c: (-c.quality, c.id))
                           if c.status == "valid" and c.final_revision == self.revision), None)
        if not self.baseline and stopped not in {"cancelled", "preflight_error"}:
            names = ("ettin", "binoculars")
            baseline = await asyncio.gather(*(self.score(n, self.source, final=True) for n in names))
            self.baseline = dict(zip(names, baseline, strict=True))
        text = winner.text if winner else self.source.text
        after = winner.detectors if winner else self.baseline
        statuses = {result["status"] for result in after.values()}
        if not winner:
            outcome = "no_valid_rewrite"
        elif statuses == {"pass"} and len(after) == 2 and after["ettin"]["profile"] == after["binoculars"]["profile"]:
            outcome = "pass"
        elif "fail" in statuses:
            outcome = "detector_failed"
        elif "inconclusive_short" in statuses or self.source.words < 150:
            outcome = "inconclusive_short"
        elif "unavailable" in statuses:
            outcome = "detector_unavailable"
        else:
            outcome = "inconclusive"
        candidates = []
        for candidate in self.history:
            calls = [call for call in self.budget.calls if call["candidate_id"] == candidate.id]
            candidates.append(asdict(candidate) | {"model_calls": calls})
        gpu_time = sum(self.gpu_seconds) if self.gpu_seconds else None
        rate = getattr(self.detectors, "gpu_hourly_cost", None)
        return {"text": text, "source": self.source.text, "hash": digest(text), "winner_id": winner.id if winner else None,
                "outcome": outcome, "stop_reason": stopped, "message": getattr(self, "error", ""),
                "before": self.baseline, "after": after, "diff": diff_view(self.source.text, text),
                "candidates": candidates, "checklist": self.checklist,
                "checklist_revision": self.revision, "counterexamples": self.counterexamples, "voice": self.voice,
                "manifest": self.detectors.manifest(), "provider": self.provider.model, "prompt_revision": PROMPT_REVISION,
                "options": asdict(self.options), "duration": time.monotonic() - self.budget.start,
                "usage": {"input_tokens": self.budget.input_tokens, "output_tokens": self.budget.output_tokens,
                          "estimated_model_spend": self.budget.spent, "calls": self.budget.calls,
                          "detector_seconds": self.detector_seconds, "gpu_compute_seconds": gpu_time,
                          "estimated_gpu_spend": gpu_time * rate / 3600 if gpu_time is not None and rate is not None else None}}

    async def run(self, text, *, sample="", requirements=""):
        self.source = validate_source(text)
        self.seen.add(digest(text))
        winner = None
        reason = "generation_limit"
        try:
            await self.prepare(sample, requirements)
            names = ("ettin", "binoculars")
            self.emit("scoring_source")
            scores = await asyncio.gather(*(self.score(name, self.source) for name in names))
            self.baseline = dict(zip(names, scores, strict=True))
            winner, reason = await self.evolve()
        except BudgetStop as exc:
            reason = str(exc)
        except (ProviderError, ValueError) as exc:
            self.error = str(exc)
            reason = "preflight_error"
        self.emit("finalizing")
        return await self.finalize(winner, reason)

    async def evolve(self):
        parents = {name: [] for name in STRATEGIES}
        best = {name: None for name in STRATEGIES}
        stalls = {name: 0 for name in STRATEGIES}
        for generation in range(1, self.options.generations + 1):
            self.check()
            self.generation = generation
            self.emit("generating")
            jobs = []
            batch = []
            for strategy, mutations in STRATEGIES.items():
                island = parents[strategy]
                restarting = stalls[strategy] >= 2
                if restarting:
                    stalls[strategy] = 0
                    best[strategy] = None
                    parents[strategy] = island[:1]
                slots = 1 if self.options.one_shot else 2
                for slot in range(slots):
                    if len(self.history) >= self.options.candidates:
                        break
                    parent = island[slot % len(island)] if island and (not restarting or slot == 0) else None
                    mutation = mutations[-1] if restarting and slot == 1 else mutations[(generation - 1 + slot) % len(mutations)]
                    candidate = Candidate(f"d{len(self.history) + 1:03}", generation, strategy, slot, mutation,
                                          self.random.randrange(2**31), parent.id if parent else None,
                                          restart_seed=restarting and parent is None)
                    batch.append(candidate)
                    self.history.append(candidate)
                    jobs.append(self.generate(candidate, parent))
                if self.options.one_shot:
                    break
            if not batch:
                return None, "candidate_limit"
            errors = await asyncio.gather(*jobs)
            self.check()
            self.emit("selecting")
            if self.add_counterexamples(batch):
                await self.refresh([*batch, *(c for island in parents.values() for c in island)])
            for strategy in STRATEGIES:
                pool = parents[strategy] + [c for c in batch if c.population == strategy]
                parents[strategy] = self.select(pool)
                if parents[strategy]:
                    rank = self.rank(parents[strategy][0])
                    stalls[strategy] = 0 if best[strategy] is None or rank > best[strategy] else stalls[strategy] + 1
                    best[strategy] = max(rank, best[strategy]) if best[strategy] is not None else rank
            valid = sorted((c for c in self.history if c.status == "valid" and c.review_revision == self.revision),
                           key=lambda c: (-c.quality, c.id))
            if self.options.early_stop and not self.options.one_shot:
                if self.source.words < 150 and valid:
                    return None, "short_input"
                finalists = [c for c in valid if c.detectors.get("ettin", {}).get("status") == "pass"
                             and c.final_revision != self.revision][:2]
                if finalists:
                    self.emit("checking_finalists")
                passed = []
                for candidate in finalists:
                    if await self.finalist(candidate):
                        passed.append(candidate)
                if self.add_counterexamples(finalists):
                    await self.refresh([c for island in parents.values() for c in island])
                elif passed:
                    return max(passed, key=lambda c: c.quality), "detectors_passed"
            if self.options.one_shot:
                return None, "one_shot"
            if any(isinstance(error, BudgetStop) for error in errors):
                return None, next(str(error) for error in errors if isinstance(error, BudgetStop))
        return None, "candidate_limit" if len(self.history) >= self.options.candidates else "generation_limit"
