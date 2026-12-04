import asyncio

from darwinwrite.detectors import detector_result
from darwinwrite.document import digest
from darwinwrite.models import BASEBALL, BaseballDemo, BudgetStop
from darwinwrite.search import Options, Search


class ScriptedDetectors:
    def __init__(self, *, bino_fails=False):
        self.calls = []
        self.bino_fails = bino_fails

    def manifest(self):
        return {"runtime": "scripted"}

    async def score(self, name, text, words, timeout):
        self.calls.append((name, digest(text)))
        score = 0.2 if name == "ettin" or self.bino_fails else 0.9
        return detector_result(name, text, [{"start": 0, "end": len(text), "score": score}],
                               words=words, thresholds={"single": 0.5})


def test_baseball_fixture_promotes_anchored_definition_failure():
    run = asyncio.run(Search(BaseballDemo(), ScriptedDetectors()).run(BASEBALL))
    assert run["outcome"] == "inconclusive_short"
    assert run["stop_reason"] == "short_input"
    assert "stimulus onset" in run["counterexamples"][0]["source_excerpt"]
    assert "only the time" in run["counterexamples"][0]["draft_excerpt"]
    assert run["checklist_revision"] == 2
    assert run["winner_id"] is not None
    assert all(item["hash"] == digest(run["text"]) for item in run["after"].values())


class LongDemo(BaseballDemo):
    @staticmethod
    def extend(text):
        return (text + " ") * 3 + text

    async def ask(self, operation, payload, schema, budget, **kwargs):
        result = await super().ask(operation, payload, schema, budget, **kwargs)
        if operation == "rewrite":
            result.edits[0].text = self.extend(result.edits[0].text)
        return result


def test_dual_pass_and_fidelity_gate():
    run = asyncio.run(Search(LongDemo(), ScriptedDetectors()).run(LongDemo.extend(BASEBALL)))
    assert run["outcome"] == "pass" and run["stop_reason"] == "detectors_passed"
    rejected = next(c for c in run["candidates"] if c["reason"] == "The definition drops stimulus onset and response initiation.")
    assert rejected["status"] == "rejected" and not rejected["detectors"]
    assert run["after"]["binoculars"]["hash"] == run["hash"]


def test_budget_fallback_scores_both_detectors():
    opts = Options(generations=1, candidates=6)
    run = asyncio.run(Search(LongDemo(), ScriptedDetectors(bino_fails=True), opts).run(LongDemo.extend(BASEBALL)))
    assert run["outcome"] == "detector_failed"
    assert run["stop_reason"] == "candidate_limit"
    assert run["after"]["ettin"]["status"] == "pass"
    assert run["after"]["binoculars"]["status"] == "fail"


def test_ablation_withholds_all_candidate_scores_until_finalization():
    opts = Options(generations=2, detector_selection=False, early_stop=False)
    detectors = ScriptedDetectors()
    run = asyncio.run(Search(LongDemo(), detectors, opts).run(LongDemo.extend(BASEBALL)))
    assert len(run["candidates"]) == 12
    assert len({hash for _, hash in detectors.calls}) == 2
    assert {name for name, key in detectors.calls if key == run["hash"]} == {"ettin", "binoculars"}


def test_stagnant_islands_reseed_and_keep_an_elite_parent():
    opts = Options(generations=4, early_stop=False)
    run = asyncio.run(Search(LongDemo(), ScriptedDetectors(), opts).run(LongDemo.extend(BASEBALL)))
    for population in ("Example-first", "Cause-first", "Targeted edits"):
        last = [c for c in run["candidates"] if c["generation"] == 4 and c["population"] == population]
        assert any(candidate["restart_seed"] and candidate["parent_id"] is None for candidate in last)
        assert any(not candidate["restart_seed"] and candidate["parent_id"] is not None for candidate in last)


def test_spend_and_cancellation_fallback():
    class CostStopped(BaseballDemo):
        async def ask(self, *args, **kwargs):
            raise BudgetStop("model_spend_limit")

    run = asyncio.run(Search(CostStopped(), ScriptedDetectors()).run(BASEBALL))
    assert (run["outcome"], run["stop_reason"], run["text"]) == ("no_valid_rewrite", "model_spend_limit", BASEBALL)

    async def cancel_run():
        cancel = asyncio.Event()
        cancel.set()
        return await Search(BaseballDemo(), ScriptedDetectors(), cancelled=cancel).run(BASEBALL)

    assert asyncio.run(cancel_run())["stop_reason"] == "cancelled"
