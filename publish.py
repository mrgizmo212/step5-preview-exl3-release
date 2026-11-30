"""Publish the verified Step-5 EXL3 checkpoint with two resource-scoped OIDC grants."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib
import json
import os
import re
import shutil
import tempfile
import threading
import time
import traceback
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

import httpx
from huggingface_hub import CommitOperationAdd, CommitOperationCopy, HfApi
from huggingface_hub.utils import HfHubHTTPError


MODEL = "SUGE212/Step-5-Preview-EXL3-184GB"
WORKFLOW_REPO = "mrgizmo212/step5-preview-exl3-release"
SOURCE_REV = "7734b7ffac118d70d8398bfa3eb0fab007eb45b1"
SOURCE_TENSORS = 2_449
SOURCE_PARAMS = 602_972_927_296
LIMIT = 183_727_012_568
STAGING = "release-staging"
MARKER = "conversion-complete.json"
CHECKSUMS = "weight-checksums.json"
INDEX = "model.safetensors.index.json"
METADATA = (MARKER, CHECKSUMS, INDEX, "config.json", "exl3_plan.json", "tokenizer.json",
            "tokenizer_config.json", "chat_template.jinja", "special_tokens_map.json",
            "LICENSE.txt", "LICENSE-CN.txt")
PACKED = {f"exl3/experts/L{i:02d}.safetensors" for i in range(3, 91)} | {
    f"exl3/body/L{i:02d}.safetensors" for i in range(92)}
CARRY = re.compile(r"model-[0-9]{5}-of-[0-9]{5}\.safetensors")
HASH = re.compile(r"[0-9a-f]{64}")
API = HfApi()
PUBLIC = HfApi(token=False)


class InvalidRelease(Exception):
    """A verification failure whose message is safe to display publicly."""


def require(condition, message):
    if not condition:
        raise InvalidRelease(message)


def retry(operation):
    for turn in range(6):
        try:
            return operation()
        except (HfHubHTTPError, httpx.HTTPStatusError) as exc:
            status = exc.response.status_code
            if status not in (408, 425, 429, 500, 502, 503, 504) or turn == 5:
                raise
        except (httpx.TransportError, OSError):
            if turn == 5:
                raise
        except RuntimeError as exc:
            if turn == 5 or not any(s in str(exc).lower() for s in
                                    ("timeout", "connection", "unexpected eof", "retry", "transient", "server error")):
                raise
        time.sleep(min(30, 2 ** turn))


class PublisherIdentity:
    def __init__(self, bucket):
        self.source = "buckets/" + bucket
        self.cache = {}
        self.lock = threading.Lock()

    def token(self, resource):
        require(resource in (self.source, MODEL), "Unapproved OIDC resource")
        with self.lock:
            saved = self.cache.get(resource)
            if saved and saved[1] > time.time() + 600:
                return saved[0]
            # GitHub supplies both values only to this workflow's OIDC-enabled job.
            address = urlsplit(os.environ["ACTIONS_ID_TOKEN_REQUEST_URL"])
            query = dict(parse_qsl(address.query, keep_blank_values=True))
            query["audience"] = "https://huggingface.co"
            url = urlunsplit(address._replace(query=urlencode(query)))
            def exchange():
                with httpx.Client(timeout=25) as client:
                    response = client.get(url, headers={"Authorization": "Bearer " +
                                                        os.environ["ACTIONS_ID_TOKEN_REQUEST_TOKEN"]})
                    response.raise_for_status()
                    response = client.post("https://huggingface.co/oauth/token", json={
                        "grant_type": "urn:ietf:params:oauth:grant-type:token-exchange",
                        "subject_token_type": "urn:ietf:params:oauth:token-type:id_token",
                        "subject_token": response.json()["value"],
                        "resource": resource,
                    })
                    response.raise_for_status()
                    return response.json()
            result = retry(exchange)
            self.cache[resource] = (result["access_token"], time.time() + int(result["expires_in"]))
            return self.cache[resource][0]


def read_public(name, revision, tmp):
    return Path(PUBLIC.hf_hub_download(MODEL, name, revision=revision, cache_dir=tmp / "public"))


def wait_for_source(identity, bucket):
    until = time.monotonic() + 3600
    while True:
        visible = retry(lambda: list(API.get_bucket_paths_info(
            bucket, ["checkpoint/" + MARKER], token=identity.token(identity.source))))
        if visible:
            return
        require(time.monotonic() < until, "The source has no completion marker after one hour")
        print("Waiting for the conversion's completion marker", flush=True)
        time.sleep(30)


def read_release(identity, bucket, tmp):
    files = {name: tmp / name for name in METADATA}
    retry(lambda: API.download_bucket_files(bucket,
          [("checkpoint/" + name, path) for name, path in files.items()],
          raise_on_missing_files=True, token=identity.token(identity.source)))
    report = json.loads(files[MARKER].read_bytes())
    require(report.get("complete") is True
            and report.get("source_revision") == SOURCE_REV
            and report.get("source_tensors") == SOURCE_TENSORS
            and report.get("source_parameters") == SOURCE_PARAMS
            and report.get("target_weight_bytes") == LIMIT, "Source coverage or byte limit differs")
    sizes = json.loads(files[CHECKSUMS].read_bytes())
    require(isinstance(sizes, dict) and PACKED <= sizes.keys() and
            any(CARRY.fullmatch(name) for name in sizes), "Incomplete routed, body, or preserved weights")
    for name, item in sizes.items():
        require(name in PACKED or bool(CARRY.fullmatch(name)), "Unexpected path in the weight manifest")
        require(type(item.get("size")) is int and item["size"] > 0
                and HASH.fullmatch(item.get("sha256", "")), "Invalid weight size or checksum")
    total = sum(item["size"] for item in sizes.values())
    require(len(sizes) == report.get("weight_files") and total == report.get("weight_bytes")
            and 0 < total <= LIMIT, "Weight file count or total violates the completion record")
    mapped = json.loads(files[INDEX].read_bytes())["weight_map"]
    require(len(mapped) == report.get("stored_tensors") and set(mapped.values()) == set(sizes),
            "Tensor index disagrees with completion record or weight files")
    cfg = json.loads(files["config.json"].read_bytes())
    require(cfg["quantization_config"].get("quant_method") == "step5_exl3" and
            cfg["text_config"]["sparse_config"].get("enabled") is True,
            "Checkpoint is missing the expected EXL3 or sparse-attention configuration")
    paths = ["checkpoint/" + name for name in sizes]
    remote = retry(lambda: list(API.get_bucket_paths_info(bucket, paths, token=identity.token(identity.source))))
    actual = {p.path.removeprefix("checkpoint/"): p.size for p in remote}
    require(actual == {name: item["size"] for name, item in sizes.items()},
            "Stored bucket objects disagree with the recorded weight sizes")
    print(f"Verified source: {SOURCE_TENSORS:,} tensors, {SOURCE_PARAMS:,} parameters, "
          f"{len(sizes)} files, {total:,} weight bytes", flush=True)
    return files, sizes, report


def known_files(revision, wanted, tmp):
    paths = list(wanted)
    verified = set()
    for start in range(0, len(paths), 60):
        batch = paths[start:start+60]
        items = retry(lambda: PUBLIC.get_paths_info(MODEL, batch, revision=revision))
        for obj in items:
            item = wanted[obj.path]
            require(obj.size == item["size"], f"Size mismatch on the Hub for {obj.path}")
            if obj.lfs:
                digest = obj.lfs.sha256
            else:
                require(obj.size <= 25_000_000, f"Large file missing Hub checksum: {obj.path}")
                digest = hashlib.sha256(read_public(obj.path, revision, tmp).read_bytes()).hexdigest()
            require(digest == item["sha256"], f"Hash mismatch on the Hub for {obj.path}")
            verified.add(obj.path)
    return verified


def stage_one(identity, bucket, name, item, tmp):
    with tempfile.TemporaryDirectory(dir=tmp) as stage:
        path = Path(stage) / "shard.safetensors"
        retry(lambda: API.download_bucket_files(bucket, [("checkpoint/" + name, path)],
              raise_on_missing_files=True, token=identity.token(identity.source)))
        op = CommitOperationAdd(name, path)
        require(op.upload_info.size == item["size"] and op.upload_info.sha256.hex() == item["sha256"],
                f"Downloaded weight differs from the manifest: {name}")
        retry(lambda: API.preupload_lfs_files(MODEL, [op], revision=STAGING, num_threads=1,
                                             token=identity.token(MODEL)))
        if op.path_or_fileobj != b"":
            require(item["size"] <= 25_000_000, f"Large file was not staged by the Hub: {name}")
            op = CommitOperationAdd(name, path.read_bytes())
        return op


def stage_weights(identity, bucket, sizes, tmp, main_head):
    retry(lambda: API.create_branch(MODEL, branch=STAGING, revision=main_head, exist_ok=True,
                                    token=identity.token(MODEL)))
    base = retry(lambda: PUBLIC.model_info(MODEL, revision=STAGING)).sha
    finished = known_files(base, sizes, tmp)
    pending = sorted(set(sizes) - finished, key=lambda name: (-sizes[name]["size"], name))
    with ThreadPoolExecutor(max_workers=3) as pool:
        while pending:
            available = shutil.disk_usage(tmp).free - 1_500_000_000
            batch = []
            for name in pending:
                if sizes[name]["size"] <= available:
                    batch.append(name)
                    available -= sizes[name]["size"]
                    if len(batch) == 3:
                        break
            require(batch, "Insufficient temporary disk for the next individual shard")
            tasks = [pool.submit(stage_one, identity, bucket, name, sizes[name], tmp) for name in batch]
            ops = [task.result() for task in tasks]
            changed = API.create_commit(MODEL, revision=STAGING, parent_commit=base, operations=ops,
                                        commit_message=f"Stage {len(batch)} verified weight files",
                                        num_threads=3, token=identity.token(MODEL))
            base = changed.oid
            finished.update(batch)
            pending = [name for name in pending if name not in finished]
            print(f"Verified and staged {len(finished)}/{len(sizes)} files "
                  f"({sum(sizes[n]['size'] for n in finished)/1e9:.2f} GB)", flush=True)
    require(known_files(base, sizes, tmp) == set(sizes), "Staging branch is incomplete")
    return base


def updated_card(text, report, has_loader):
    status = (f"**Release status.** The published checkpoint contains {report['weight_files']} weight files "
              f"totaling {report['weight_bytes']:,} bytes ({report['weight_bytes']/1e9:.3f} GB). "
              f"All {SOURCE_TENSORS:,} source tensors and {SOURCE_PARAMS:,} source parameters are represented. "
              "Per-file hashes and sizes are in [weight-checksums.json](./weight-checksums.json).")
    revised, found = re.subn(r"^\*\*Release status\.\*\*[^\n]*", status, text, count=1, flags=re.M)
    if not found:
        revised = text.rstrip() + "\n\n" + status + "\n"
    original = "The accompanying vLLM integration targets a single NVIDIA B300."
    if not has_loader:
        revised = revised.replace(original, "The custom vLLM integration targets a single NVIDIA B300. "
                                  "Its package is pending public upload.")
    return revised


def verify_main(revision, files, sizes, report, tmp):
    info = retry(lambda: PUBLIC.model_info(MODEL, revision=revision))
    require(not info.private and info.sha == revision, "The final revision is not anonymously accessible")
    require(known_files(revision, sizes, tmp) == set(sizes), "Incomplete public weight files")
    require({s.rfilename for s in info.siblings if s.rfilename.endswith(".safetensors")} == set(sizes),
            "The public revision has unexpected or missing weight files")
    for name, private_path in files.items():
        fetched = retry(lambda: read_public(name, revision, tmp))
        require(hashlib.sha256(fetched.read_bytes()).digest() ==
                hashlib.sha256(private_path.read_bytes()).digest(), f"Public metadata mismatch: {name}")
    total = sum(x["size"] for x in sizes.values())
    summary = (f"Verified public checkpoint at https://huggingface.co/{MODEL}/tree/{revision}\n\n"
               f"{len(sizes)} weight files, {total:,} bytes ({total/1e9:.3f} GB), "
               f"{LIMIT-total:,} bytes below the limit. "
               f"All {report['source_tensors']:,} source tensors and {report['source_parameters']:,} parameters verified.\n")
    print("PUBLIC_CHECKPOINT_VERIFIED", revision, total, flush=True)
    Path(os.environ["GITHUB_STEP_SUMMARY"]).write_text(summary)


def main():
    require(os.environ.get("GITHUB_REPOSITORY") == WORKFLOW_REPO and
            os.environ.get("GITHUB_REF") == "refs/heads/main", "Unexpected executing repository or branch")
    bucket = os.environ["HF_SOURCE_BUCKET"]
    require(bool(re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", bucket)), "Missing source configuration")
    identity = PublisherIdentity(bucket)
    retry(lambda: API.bucket_info(bucket, token=identity.token(identity.source)))
    identity.token(MODEL)
    print("Read grant for source and write grant for destination acquired", flush=True)
    wait_for_source(identity, bucket)
    with tempfile.TemporaryDirectory(dir=os.environ.get("RUNNER_TEMP")) as scratch:
        tmp = Path(scratch)
        files, sizes, report = read_release(identity, bucket, tmp)
        head = retry(lambda: PUBLIC.model_info(MODEL))
        names = {f.rfilename for f in head.siblings}
        if MARKER in names:
            verify_main(head.sha, files, sizes, report, tmp)
            return
        staged = stage_weights(identity, bucket, sizes, tmp, head.sha)
        head = retry(lambda: PUBLIC.model_info(MODEL))
        names = {f.rfilename for f in head.siblings}
        if MARKER in names:
            verify_main(head.sha, files, sizes, report, tmp)
            return
        card = read_public("README.md", head.sha, tmp).read_text()
        operations = [CommitOperationCopy(name, name, src_revision=staged) for name in sorted(sizes)]
        for name, path in files.items():
            if name in names and name in ("LICENSE.txt", "LICENSE-CN.txt"):
                require(read_public(name, head.sha, tmp).read_bytes() == path.read_bytes(),
                        f"Source license differs from the public license: {name}")
            else:
                operations.append(CommitOperationAdd(name, path))
        has_loader = any(n.endswith(".whl") and n.startswith("serving/") for n in names) or \
                     "serving/step5_vllm/__init__.py" in names
        operations.append(CommitOperationAdd("README.md", updated_card(card, report, has_loader).encode()))
        commit = API.create_commit(MODEL, operations=operations, parent_commit=head.sha,
                                   commit_message="Publish the complete verified Step-5 EXL3 checkpoint",
                                   num_threads=3, token=identity.token(MODEL))
        verify_main(commit.oid, files, sizes, report, tmp)


if __name__ == "__main__":
    try:
        main()
    except InvalidRelease as exc:
        print(f"Release validation failed: {exc}", flush=True)
        raise SystemExit(1)
    except Exception as exc:
        status = getattr(getattr(exc, "response", None), "status_code", None)
        print("Transfer stopped:", type(exc).__name__, f"HTTP {status}" if status else "", flush=True)
        frames = [f.name + "@" + str(f.lineno) for f in traceback.extract_tb(exc.__traceback__)
                  if Path(f.filename).name == "publish.py"]
        print("Publisher location:", " > ".join(frames), flush=True)
        response = getattr(exc, "response", None)
        if response is not None:
            try:
                code = response.json().get("error", "")
                if isinstance(code, str) and re.fullmatch(r"[A-Za-z_]{1,40}", code):
                    print("Provider error code:", code, flush=True)
            except (AttributeError, ValueError):
                pass
        # Do not print authenticated URLs or tokens from third-party exceptions.
        raise SystemExit(1)
