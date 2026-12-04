"""Private, single-GPU Binoculars worker using the pinned upstream score."""
import asyncio
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .detectors import CoverageError, FALCONS, FALCON_HASHES, POLICY_REVISION, verify_artifact, windows
from .document import MAX_BYTES, digest

TOKENIZER_BLOB = "24f2d2e20d26ae4f0729da0d008e0ee6d81fc560"


def timed_score(model, text):
    started = time.monotonic()
    result = model.score(text)
    return result, time.monotonic() - started


class Binoculars:
    def __init__(self):
        import torch
        import transformers
        from huggingface_hub import snapshot_download
        from transformers import AutoModelForCausalLM, AutoTokenizer

        if torch.__version__.split("+")[0] != "2.8.0" or transformers.__version__ != "4.57.6":
            raise RuntimeError("Install the pinned GPU dependencies.")
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise RuntimeError("Binoculars requires a BF16-capable NVIDIA GPU.")
        directories = []
        for (repo, rev), expected in zip(FALCONS, FALCON_HASHES, strict=True):
            folder = snapshot_download(repo, revision=rev, allow_patterns=["*.safetensors", "*.json", "LICENSE*"])
            for index, checksum in enumerate(expected, 1):
                verify_artifact(Path(folder) / f"model-0000{index}-of-00002.safetensors", checksum)
            verify_artifact(Path(folder) / "tokenizer.json", TOKENIZER_BLOB)
            directories.append(folder)
        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(directories[0], trust_remote_code=False)
        self.tokenizer.pad_token = self.tokenizer.pad_token or self.tokenizer.eos_token
        self.models = [
            AutoModelForCausalLM.from_pretrained(folder, torch_dtype=torch.bfloat16, use_safetensors=True,
                                                device_map={"": "cuda:0"}, trust_remote_code=False).eval()
            for folder in directories
        ]

    def score(self, text):
        torch = self.torch
        functional = torch.nn.functional
        scored = []
        with torch.inference_mode():
            for start, end in windows(text, lambda part: len(self.tokenizer.encode(part))):
                inputs = self.tokenizer(text[start:end], return_tensors="pt", return_token_type_ids=False).to("cuda:0")
                ids = inputs.input_ids
                if ids.shape[1] < 2:
                    raise CoverageError("a window contains fewer than two tokens")
                observer, performer = (model(**inputs, use_cache=False).logits for model in self.models)
                ce = functional.cross_entropy(performer[:, :-1, :].contiguous().transpose(1, 2),
                                              ids[:, 1:].contiguous(), reduction="none")
                shifted_mask = inputs.attention_mask[:, 1:]
                perplexity = (ce * shifted_mask).sum(1) / shifted_mask.sum(1)
                probs = functional.softmax(observer, dim=-1)
                cross = functional.cross_entropy(
                    performer.flatten(0, 1), probs.flatten(0, 1), reduction="none",
                )
                mask = ids.flatten() != self.tokenizer.pad_token_id
                entropy = (cross * mask).sum() / mask.sum()
                score = (perplexity.cpu().float() / entropy.cpu().float()).item()
                scored.append({"start": start, "end": end, "score": score})
        return scored


@asynccontextmanager
async def lifespan(app):
    app.state.model = await asyncio.to_thread(Binoculars)
    # One inference thread keeps memory use and execution order bounded even if a client disconnects.
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=1) as executor:
        app.state.executor = executor
        app.state.lock = asyncio.Lock()
        yield


app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)


class ScoreRequest(BaseModel):
    text: str = Field(max_length=MAX_BYTES)


@app.post("/score")
async def score(body: ScoreRequest):
    if len(body.text.encode()) > MAX_BYTES:
        raise HTTPException(413, "Input exceeds 128 KiB.")
    async with app.state.lock:
        try:
            result, elapsed = await asyncio.get_running_loop().run_in_executor(
                app.state.executor, timed_score, app.state.model, body.text,
            )
        except CoverageError as exc:
            raise HTTPException(422, str(exc)) from exc
    return {"revision": POLICY_REVISION, "hash": digest(body.text), "windows": result, "compute_seconds": elapsed}
