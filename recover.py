"""Repair the two preserved Step-5 shards and publish the saved EXL3 weights on CPU."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
import hashlib
import json
import math
import os
import re
import shutil
import struct
import tempfile
import time
import traceback

import httpx
from huggingface_hub import CommitOperationAdd
from huggingface_hub.utils import HfHubHTTPError

from publish import (API, PUBLIC, MODEL, WORKFLOW_REPO, SOURCE_REV, SOURCE_PARAMS,
                     SOURCE_TENSORS, LIMIT, PACKED, INDEX, CHECKSUMS, MARKER, HASH,
                     InvalidRelease, PublisherIdentity, read_public, require,
                     retry, updated_card, verify_main)

BASE = "stepfun-ai/Step-5-Preview-BF16"
FIRST = "model-00001.safetensors"
LAST = "model-00024.safetensors"
MTP = "model-mtp3-full-00001.safetensors"
VISION = "model-vit-00001.safetensors"
BASE_FILES = ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json",
              "chat_template.jinja", "LICENSE.txt", "LICENSE-CN.txt")
CHUNK = 8 << 20
PACKED_PLAN_HASH = "453fc527520f2f6d14fd6f1158351ed343f0e62755106122eeffd3c569441fad"


def group_kind(key):
    match = re.fullmatch(r"model\.layers\.(\d+)\.(.+)\.weight", key)
    if match is None or int(match[1]) >= 92:
        return "carry", None
    layer, projection = int(match[1]), match[2]
    if re.fullmatch(r"moe\.(gate|up|down)_proj", projection):
        return "expert", layer
    if re.fullmatch(r"self_attn\.[qkvo]_proj", projection):
        return "attention", layer
    if re.fullmatch(r"share_expert\.(gate|up|down)_proj", projection):
        return "shared", layer
    if re.fullmatch(r"mlp\.(gate|up|down)_proj", projection):
        return "dense", layer
    return "carry", layer


def write_json(path, value):
    with path.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, sort_keys=True, separators=(",", ":"))
    return path


def upstream(name, tmp):
    return Path(retry(lambda: PUBLIC.hf_hub_download(BASE, name, revision=SOURCE_REV,
                                                      cache_dir=tmp / "upstream")))


def bucket_info(identity, bucket, names):
    found = {}
    for start in range(0, len(names), 40):
        batch = names[start:start + 40]
        items = retry(lambda: list(API.get_bucket_paths_info(
            bucket, batch, token=identity.token(identity.source))))
        found.update({item.path: item for item in items})
    require(set(found) == set(names), "Missing saved conversion files in the source bucket")
    return found


def download(identity, bucket, items):
    retry(lambda: API.download_bucket_files(bucket, items, raise_on_missing_files=True,
                                           token=identity.token(identity.source)))


def receipt_name(relative):
    folder, name = relative.split("/")[1:]
    return f"conversion/finished-layers/{folder}-{name[1:3]}.json"


@dataclass
class Recovery:
    canonical: dict
    protected: dict
    source_for: dict
    remote: dict
    receipts: dict
    original_hashes: dict
    plan: dict
    budget: dict
    files: dict


def read_recovery(identity, bucket, tmp):
    owner = json.loads(upstream(INDEX, tmp).read_bytes())["weight_map"]
    control = ["conversion/budget.json", "conversion/source-headers.json", "conversion/exl3-plan.json"]
    receipts = {name: receipt_name(name) for name in sorted(PACKED)}
    downloads = control + list(receipts.values())
    objects = bucket_info(identity, bucket, downloads)
    folder = tmp / "inputs"
    folder.mkdir()
    for start in range(0, len(downloads), 40):
        download(identity, bucket, [(objects[name], folder / Path(name).name)
                                    for name in downloads[start:start + 40]])
    budget = json.loads((folder / "budget.json").read_bytes())
    headers = json.loads((folder / "source-headers.json").read_bytes())
    plan = json.loads((folder / "exl3-plan.json").read_bytes())
    plan_hash = hashlib.sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest()
    require(plan_hash == PACKED_PLAN_HASH, "The saved allocation plan differs from this conversion")
    require((budget["source"], budget["revision"], budget["target_weight_bytes"],
             budget["original_tensor_count"], budget["original_parameters"]) ==
            (BASE, SOURCE_REV, LIMIT, SOURCE_TENSORS, SOURCE_PARAMS), "Source identity or budget mismatch")
    require(budget["body_bits"] == {"attention": 5, "shared": 6, "dense": 6},
            "Body allocation differs from this conversion")
    require(set(headers) == set(owner.values()) and len(headers) == 26 and len(owner) == SOURCE_TENSORS,
            "The source index or inventory is incomplete")
    require(sum(math.prod(headers[file][key]["shape"]) for key, file in owner.items()) == SOURCE_PARAMS,
            "Source parameter count differs from the pinned model")

    sources = sorted(headers)
    by_source = {s: f"model-{i:05d}-of-{len(sources):05d}.safetensors" for i, s in enumerate(sources, 1)}
    source_for = {out: s for s, out in by_source.items()}
    canonical = {name: {} for name in set(source_for) | PACKED}
    protected, extra = {}, {}
    for source, table in headers.items():
        require(all(k in owner for k in table), "A source tensor is absent from the upstream index")
        protected[by_source[source]] = {k: t for k, t in table.items() if group_kind(k)[0] == "carry"}
        discarded = {k for k in table if owner[k] != source}
        if discarded:
            extra[source] = discarded
    require(set(extra) == {FIRST, LAST} and extra[FIRST] == {"model.embed_tokens.weight"} and
            owner["model.embed_tokens.weight"] == LAST and len(extra[LAST]) == 17 and
            all(k.startswith("model.layers.92.") and owner[k] == MTP for k in extra[LAST]),
            "Observed duplicate names differ from the two diagnosed shards")
    for key, source in owner.items():
        kind, layer = group_kind(key)
        if kind == "carry":
            name = by_source[source]
        elif kind == "expert":
            name = f"exl3/experts/L{layer:02d}.safetensors"
        else:
            name = f"exl3/body/L{layer:02d}.safetensors"
        canonical[name][key] = headers[source][key]
    require(all(canonical.values()) and len(canonical) == 206, "The planned release is missing weight groups")

    remote = bucket_info(identity, bucket, ["checkpoint/" + n for n in sorted(canonical)])
    remote = {k.removeprefix("checkpoint/"): v for k, v in remote.items()}
    checked = {}
    for name, receipt_path in receipts.items():
        record = json.loads((folder / Path(receipt_path).name).read_bytes())
        category, basename = name.split("/")[1:]
        require(record["plan_sha256"] == plan_hash and record["file"] == name and
                record["category"] == category and record["layer"] == int(basename[1:3]) and
                record["size"] == remote[name].size and HASH.fullmatch(record["sha256"]) is not None,
                f"Invalid saved receipt for {name}")
        checked[name] = record

    reference = retry(lambda: list(PUBLIC.get_paths_info(BASE, [LAST, MTP, VISION], revision=SOURCE_REV)))
    require({f.path for f in reference} == {LAST, MTP, VISION}, "Missing upstream preserved shard references")
    hashes = {f.path: f.lfs.sha256 for f in reference if f.lfs and f.lfs.sha256}
    for item in reference:
        if item.path not in hashes:
            from huggingface_hub import hf_hub_url
            url = hf_hub_url(BASE, item.path, revision=SOURCE_REV)
            def hash_reference():
                digest = hashlib.sha256()
                with httpx.stream("GET", url, follow_redirects=True, timeout=120) as response:
                    response.raise_for_status()
                    for chunk in response.iter_bytes(CHUNK):
                        digest.update(chunk)
                return digest.hexdigest()
            hashes[item.path] = retry(hash_reference)
    files = {name: upstream(name, tmp) for name in BASE_FILES}
    config = json.loads(upstream("config.json", tmp).read_bytes())
    require(config["text_config"]["sparse_config"]["enabled"] is True, "Native sparse attention is disabled")
    config["quantization_config"] = {"quant_method": "step5_exl3", "expert_layers": list(range(3, 91)),
                                     "body_layers": list(range(92)), "n_experts": 352,
                                     "body_format": "exl3", "codebook": "mul1"}
    files["config.json"] = write_json(tmp / "config.json", config)
    files["exl3_plan.json"] = write_json(tmp / "exl3_plan.json", plan)
    before = sum(remote[n].size for n in remote)
    print(f"Source verified: {len(owner):,} canonical tensors, {SOURCE_PARAMS:,} parameters, "
          f"{len(checked)} saved layer receipts and 26 preserved shards. "
          f"18 noncanonical copies in two files; {before:,} physical bytes before repair.", flush=True)
    return Recovery(canonical, protected, source_for, remote, checked, hashes, plan, budget, files)


def distinct_object(pairs):
    result = dict(pairs)
    require(len(result) == len(pairs), "Duplicate field in a safetensors header")
    return result


def read_header(path):
    total = path.stat().st_size
    with path.open("rb") as handle:
        prefix = handle.read(8)
        require(len(prefix) == 8, "Truncated safetensors preamble")
        length, = struct.unpack("<Q", prefix)
        require(2 <= length <= min(total - 8, 64 << 20), "Invalid safetensors header size")
        table = json.loads(handle.read(length), object_pairs_hook=distinct_object)
    metadata = table.pop("__metadata__", None)
    ranges = sorted(t["data_offsets"] for t in table.values())
    pos = 0
    for a, b in ranges:
        require(a == pos and a <= b, "Noncontiguous data offsets in a saved weight file")
        pos = b
    require(pos + length + 8 == total, "Safetensors payload size disagrees with the file")
    return table, length + 8, metadata


def byte_length(tensor):
    a, b = tensor["data_offsets"]
    return b - a


def protected_layout(actual, expected):
    require(set(actual) == set(expected), "A retained shard has missing or extra tensor names")
    for key, src in expected.items():
        got = actual[key]
        require(got["dtype"] == src["dtype"] and got["shape"] == src["shape"] and
                byte_length(got) == byte_length(src), f"Preserved tensor shape or dtype differs: {key}")


def rewrite_protected(source, dest, table, offset, metadata, owners):
    keep = sorted(owners, key=lambda k: table[k]["data_offsets"])
    header, end = {}, 0
    for key in keep:
        width = byte_length(table[key])
        header[key] = {**table[key], "data_offsets": [end, end + width]}
        end += width
    if metadata is not None:
        header["__metadata__"] = metadata
    raw = json.dumps(header, ensure_ascii=False, separators=(",", ":")).encode()
    raw += b" " * (-len(raw) % 8)
    retained_hash = hashlib.sha256()
    with source.open("rb") as inp, dest.open("wb") as out:
        out.write(struct.pack("<Q", len(raw)))
        out.write(raw)
        for key in keep:
            start, stop = table[key]["data_offsets"]
            inp.seek(offset + start)
            left = stop - start
            while left:
                chunk = inp.read(min(CHUNK, left))
                require(bool(chunk), "Truncated input while repairing preserved weights")
                out.write(chunk)
                retained_hash.update(chunk)
                left -= len(chunk)
    actual, payload, _ = read_header(dest)
    protected_layout(actual, owners)
    with dest.open("rb") as check:
        check.seek(payload)
        require(hashlib.file_digest(check, "sha256").digest() == retained_hash.digest(),
                "Rewritten payload differs from the selected input bytes")
    return actual, dest


def packed_layout(actual, sources, plan, body_bits):
    names = set()
    for key, spec in sources.items():
        kind, layer = group_kind(key)
        rows, cols = spec["shape"][-2:]
        if kind == "expert":
            bits_by_expert = plan["layers"][str(layer)]["k"]
            require(len(bits_by_expert) == spec["shape"][0] == 352, "Invalid routed expert allocation")
            proj = key.split(".")[-2]
            prefixes = ((f"model.layers.{layer}.moe.experts.{i}.{proj}", bits)
                        for i, bits in enumerate(bits_by_expert))
        else:
            prefixes = [(key.rsplit(".", 1)[0], body_bits[kind])]
        for prefix, bits in prefixes:
            pieces = {s: prefix + "." + s for s in ("trellis", "suh", "svh", "mul1")}
            require(all(n in actual for n in pieces.values()), f"Missing packed tensor component for {prefix}")
            weight = actual[pieces["trellis"]]
            require(weight["shape"] == [cols // 16, rows // 16, 16 * bits] and
                    byte_length(weight) == rows * cols * bits // 8, f"Packed allocation differs for {prefix}")
            for suffix, count in (("suh", cols), ("svh", rows)):
                scale = actual[pieces[suffix]]
                require(math.prod(scale["shape"]) == count and scale["dtype"] == "F16" and
                        byte_length(scale) == 2 * count, f"Scale vector differs for {prefix}")
            names.update(pieces.values())
    require(names == set(actual), "A packed layer contains unexpected tensor names")


def prepare_weight(identity, bucket, data, name, tmp):
    remote = data.remote[name]
    with tempfile.TemporaryDirectory(dir=tmp) as working:
        source = Path(working) / "saved.safetensors"
        download(identity, bucket, [(remote, source)])
        require(source.stat().st_size == remote.size, f"Bucket download has the wrong size for {name}")
        table, payload, meta = read_header(source)
        release_path = source
        if name in data.receipts:
            packed_layout(table, data.canonical[name], data.plan, data.budget["body_bits"])
        else:
            original = data.source_for[name]
            protected_layout(table, data.protected[name])
            if original in {FIRST, LAST}:
                if original in data.original_hashes:
                    with source.open("rb") as handle:
                        require(hashlib.file_digest(handle, "sha256").hexdigest() == data.original_hashes[original],
                                f"Input {name} differs from the pinned upstream shard")
                removed = len(table) - len(data.canonical[name])
                require(removed == (1 if original == FIRST else 17), "Incorrect duplicate count before rewrite")
                table, release_path = rewrite_protected(source, Path(working) / "canonical.safetensors",
                                                        table, payload, meta, data.canonical[name])
                print(f"Repaired {name}: removed {removed} extra copies; "
                      f"{len(table)} canonical tensors retained byte-for-byte.", flush=True)
            else:
                protected_layout(table, data.canonical[name])
        op = CommitOperationAdd(name, release_path)
        item = {"size": op.upload_info.size, "sha256": op.upload_info.sha256.hex()}
        if name in data.receipts:
            receipt = data.receipts[name]
            require((item["size"], item["sha256"]) == (receipt["size"], receipt["sha256"]),
                    f"Saved layer checksum differs for {name}")
        elif data.source_for[name] in {MTP, VISION}:
            require(item["sha256"] == data.original_hashes[data.source_for[name]],
                    f"Full-precision upstream checksum differs for {name}")
        # Preupload makes no published commit. Hold this operation until all 206 files pass.
        retry(lambda: API.preupload_lfs_files(MODEL, [op], revision="main", num_threads=1,
                                             token=identity.token(MODEL)))
        if op.path_or_fileobj != b"" and not getattr(op, "_is_uploaded", False):
            require(item["size"] <= 25_000_000, f"Large file could not be staged on Hugging Face: {name}")
            op = CommitOperationAdd(name, release_path.read_bytes())
        return op, item, list(table), sum(map(byte_length, table.values()))


def disk_needed(data, name):
    size = data.remote[name].size
    if data.source_for.get(name) in {FIRST, LAST}:
        size += sum(map(byte_length, data.canonical[name].values())) + (4 << 20)
    return size


def prepare_all(identity, bucket, data, tmp):
    needed = {name: disk_needed(data, name) for name in data.remote}
    pending = sorted(needed, key=lambda n: -needed[n])
    ops, sizes, index = {}, {}, {}
    payload = 0
    with ThreadPoolExecutor(max_workers=3) as pool:
        while pending:
            room = shutil.disk_usage(tmp).free - 1_500_000_000
            batch = []
            for name in pending:
                if needed[name] <= room:
                    room -= needed[name]
                    batch.append(name)
                if len(batch) == 3:
                    break
            require(batch, "Insufficient temporary space for the next single shard")
            futures = {pool.submit(prepare_weight, identity, bucket, data, n, tmp): n for n in batch}
            for future in as_completed(futures):
                name = futures[future]
                op, item, keys, size = future.result()
                require(not any(k in index for k in keys), f"Duplicate output tensor name in {name}")
                index.update(dict.fromkeys(keys, name))
                sizes[name] = item
                ops[name] = op
                payload += size
                pending.remove(name)
            verified = sum(v["size"] for v in sizes.values())
            print(f"Verified and transferred {len(sizes)}/206 weight files ({verified / 1e9:.2f} GB)",
                  flush=True)
    total = sum(v["size"] for v in sizes.values())
    require(len(sizes) == 206 and set(sizes) == set(index.values()) == set(data.canonical),
            "Incomplete weight file inventory")
    require(0 < payload <= total <= LIMIT, "Recovered weights exceed the checkpoint byte limit")
    report = {"complete": True, "source_tensors": SOURCE_TENSORS, "source_parameters": SOURCE_PARAMS,
              "stored_tensors": len(index), "weight_files": len(sizes), "weight_bytes": total,
              "target_weight_bytes": LIMIT, "source_revision": SOURCE_REV}
    data.files[INDEX] = write_json(tmp / INDEX, {"metadata": {"total_size": payload}, "weight_map": index})
    data.files[CHECKSUMS] = write_json(tmp / CHECKSUMS, sizes)
    data.files[MARKER] = write_json(tmp / MARKER, report)
    print(f"RECOVERY_VERIFIED {len(sizes)} files, {len(index):,} stored tensors, {total:,} weight bytes, "
          f"{LIMIT-total:,} bytes below the limit", flush=True)
    return ops, sizes, report


def publish_complete(identity, ops, sizes, files, report, tmp):
    for attempt in range(6):
        head = retry(lambda: PUBLIC.model_info(MODEL, revision="main"))
        names = {s.rfilename for s in head.siblings}
        if MARKER in names:
            verify_main(head.sha, files, sizes, report, tmp)
            return
        require({n for n in names if n.endswith(".safetensors")} <= set(sizes),
                "Unexpected pre-existing weights on the public repository")
        card = read_public("README.md", head.sha, tmp).read_text()
        has_loader = any(n.startswith("serving/") and n.endswith(".whl") for n in names)
        additions = [ops[n] for n in sorted(ops)]
        for name, path in files.items():
            if name.startswith("LICENSE") and name in names:
                require(read_public(name, head.sha, tmp).read_bytes() == path.read_bytes(),
                        "Existing license and pinned source license differ")
            else:
                additions.append(CommitOperationAdd(name, path))
        additions.append(CommitOperationAdd("README.md", updated_card(card, report, has_loader).encode()))
        try:
            commit = API.create_commit(MODEL, revision="main", parent_commit=head.sha,
                                       operations=additions, token=identity.token(MODEL),
                                       commit_message="Publish the verified full Step-5 EXL3 checkpoint",
                                       num_threads=3)
        except (HfHubHTTPError, httpx.HTTPStatusError) as exc:
            if exc.response.status_code not in (408, 409, 412, 425, 429, 500, 502, 503, 504) or attempt == 5:
                raise
        except (httpx.TransportError, OSError):
            if attempt == 5:
                raise
        else:
            verify_main(commit.oid, files, sizes, report, tmp)
            return
        time.sleep(min(30, 2 ** attempt))


def main():
    require(os.environ.get("GITHUB_REPOSITORY") == WORKFLOW_REPO and
            os.environ.get("GITHUB_REF") == "refs/heads/main", "Unexpected recovery workflow origin")
    bucket = os.environ["HF_SOURCE_BUCKET"]
    require(bool(re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", bucket)), "Missing source configuration")
    identity = PublisherIdentity(bucket)
    require(retry(lambda: API.bucket_info(bucket, token=identity.token(identity.source))).private,
            "Expected a private source bucket")
    identity.token(MODEL)
    with tempfile.TemporaryDirectory(dir=os.environ.get("RUNNER_TEMP")) as folder:
        tmp = Path(folder)
        data = read_recovery(identity, bucket, tmp)
        ops, sizes, report = prepare_all(identity, bucket, data, tmp)
        publish_complete(identity, ops, sizes, data.files, report, tmp)


if __name__ == "__main__":
    try:
        main()
    except InvalidRelease as exc:
        print(f"Recovery validation failed: {exc}", flush=True)
        raise SystemExit(1)
    except Exception as exc:
        status = getattr(getattr(exc, "response", None), "status_code", None)
        print("Recovery stopped:", type(exc).__name__, f"HTTP {status}" if status else "", flush=True)
        frames = [f.name + "@" + str(f.lineno) for f in traceback.extract_tb(exc.__traceback__)
                  if Path(f.filename).name in ("publish.py", "recover.py")]
        print("Recovery location:", " > ".join(frames), flush=True)
        if isinstance(exc, KeyError) and isinstance(exc.args[0], str) and re.fullmatch(r"[\w.]{1,100}", exc.args[0]):
            print("Missing field:", exc.args[0], flush=True)
        raise SystemExit(1)
