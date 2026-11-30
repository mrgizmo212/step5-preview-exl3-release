"""Serve the verified TTG AI Step-5 EXL3 release from a local or Runpod model cache."""

import hashlib
import json
import os
from pathlib import Path


REPO = "TTGAI/Step-5-Preview-EXL3"
WEIGHT_REVISION = "1a9c3d8da47d8b681a31be5072a60fa5c3f0284d"
MANIFEST_SHA256 = "cb4f831c3d8d0cb00749b30b28c38ec797201294ca6b5a9a569bf6fa773f7113"


def verified_snapshot(folder):
    manifest = folder / "weight-checksums.json"
    if not manifest.is_file():
        return False
    raw = manifest.read_bytes()
    if hashlib.sha256(raw).hexdigest() != MANIFEST_SHA256:
        return False
    try:
        files = json.loads(raw)
        complete = json.loads((folder / "conversion-complete.json").read_bytes())
        required = ("config.json", "model.safetensors.index.json", "chat_template.jinja", "tokenizer.json")
        return (
            complete.get("complete") is True
            and complete.get("weight_bytes") == 183_669_102_168
            and all((folder / name).is_file() for name in required)
            and all((folder / name).stat().st_size == entry["size"] for name, entry in files.items())
        )
    except (FileNotFoundError, json.JSONDecodeError):
        return False


def checkpoint():
    override = os.getenv("STEP5_CHECKPOINT")
    if override:
        folder = Path(override)
        if not verified_snapshot(folder):
            raise RuntimeError(f"Incomplete or different Step-5 weight revision at {folder}")
        return folder
    cache = Path("/runpod-volume/huggingface-cache/hub") / ("models--" + REPO.replace("/", "--"))
    snapshots = cache / "snapshots"
    main_ref = cache / "refs" / "main"
    revisions = [main_ref.read_text().strip()] if main_ref.is_file() else []
    revisions.append(WEIGHT_REVISION)
    candidates = [snapshots / r for r in revisions] + sorted(snapshots.glob("*"))
    for folder in dict.fromkeys(candidates):
        if verified_snapshot(folder):
            return folder
    raise RuntimeError(f"Set the Runpod cached Model to {REPO}, or mount the verified weights at STEP5_CHECKPOINT.")


def arguments(folder):
    context = int(os.getenv("STEP5_MAX_MODEL_LEN", "8192"))
    sequences = int(os.getenv("STEP5_MAX_NUM_SEQS", "1"))
    chunk = min(context, int(os.getenv("STEP5_PREFILL_CHUNK", "4096")))
    draft = int(os.getenv("STEP5_MTP_TOKENS", "0"))
    host_layers = int(os.getenv("STEP5_EXL3_HOST_LAYERS", "0"))
    if not 1 <= sequences <= chunk or context <= 0 or draft not in range(4) or host_layers not in range(89):
        raise ValueError("Check the context, prefill chunk, sequence count, MTP tokens and host layers")
    args = [
        "vllm", "serve", str(folder), "--served-model-name", "step5-preview-exl3",
        "--host", "0.0.0.0", "--port", os.getenv("PORT", "8000"),
        "--load-format", "step5_exl3", "--quantization", "step5_exl3",
        "--dtype", "bfloat16", "--kv-cache-dtype", "auto", "--tensor-parallel-size", "1",
        "--max-model-len", str(context), "--max-num-seqs", str(sequences),
        "--max-num-batched-tokens", str(chunk), "--enable-chunked-prefill", "--enforce-eager",
        "--reasoning-parser", "step5", "--enable-auto-tool-choice", "--tool-call-parser", "step5",
    ]
    if draft:
        args.extend(["--speculative-config", json.dumps({
            "method": "mtp", "num_speculative_tokens": draft,
            "draft_load_config": {"load_format": "step5_exl3"},
        })])
    return args


if __name__ == "__main__":
    model_dir = checkpoint()
    print(f"Serving {REPO} from {model_dir}", flush=True)
    command = arguments(model_dir)
    os.execvp(command[0], command)
