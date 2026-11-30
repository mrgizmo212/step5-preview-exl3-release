# Run TTG AI Step-5 Preview EXL3

Our vLLM plugin reads the packed EXL3 experts, runs them with Triton, and loads Step-5’s original vision and multi-token prediction weights. Our first deployment target is **one NVIDIA B300 with 288 GB of VRAM**. We validated the package, sampled weight decoding, native loading on reduced fixtures and Triton kernel compilation for B300. Full-checkpoint generation on a physical GPU is still unverified.

[Loader wheel](./ttg_step5_vllm-0.1.0-py3-none-any.whl) · [Worker Dockerfile](./runpod/Dockerfile) · [Public checkpoint](https://huggingface.co/TTGAI/Step-5-Preview-EXL3)

## Create a Runpod Serverless endpoint

1. Open **Settings → Connections → GitHub** in Runpod. Give Runpod access to the release repository. The owner can select `mrgizmo212/step5-preview-exl3-release` directly. Other users can fork the repository into their own account.
2. Open **Serverless → New Endpoint → Import Git Repository**. Select the release repository, branch **main** and Dockerfile path **serving/runpod/Dockerfile**. Use the repository root as the build context if prompted. The image installs our loader alongside the pinned CUDA 13.2 build of vLLM.
3. Name the endpoint **step5-preview-exl3** and select **Load Balancer**. Select **one NVIDIA B300 (288 GB) per worker** if available in your account. Set **active workers to 0** and **maximum workers to 1** for the first deployment.
4. In **Model**, enter `TTGAI/Step-5-Preview-EXL3`. Runpod caches the public weights. The worker locates the cache and checks the release manifest and all 206 file lengths before opening the model.
5. Expose HTTP port **8000**. Set `PORT=8000`, `PORT_HEALTH=8000` and `HEALTH_CHECK_PATH=/health`. Select a **CUDA 13.2-compatible driver**. We suggest **1,800 seconds** for the first initialization and **60 seconds** idle timeout. Initialization and idle time are billable once a worker starts.
6. Click **Deploy Endpoint**. Open **Builds** for the image build and **Workers → Logs** for model loading. The first configuration allows **one request**, **8,192 total tokens**, and **zero draft tokens**. A request can wake the first worker. If it is still initializing, retry after its logs show vLLM is ready.
7. Set `RUNPOD_API_KEY` and `ENDPOINT_ID` in your shell. List the served model, then send a short request. The second response should contain a generated assistant message.

```bash
curl --fail-with-body "https://${ENDPOINT_ID}.api.runpod.ai/v1/models" \
  -H "Authorization: Bearer ${RUNPOD_API_KEY}"

curl --fail-with-body "https://${ENDPOINT_ID}.api.runpod.ai/v1/chat/completions" \
  -H "Authorization: Bearer ${RUNPOD_API_KEY}" \
  -H "Content-Type: application/json" \
  -d '{"model":"step5-preview-exl3","messages":[{"role":"user","content":"What is 2 + 2?"}],"max_tokens":128,"temperature":0}'
```

To target **262,144 total tokens**, set `STEP5_MAX_MODEL_LEN=262144`. To enable Step-5’s three native draft layers, set `STEP5_MTP_TOKENS=3`. Change one setting at a time after the first response. Available cache determines the usable context and concurrency. Runpod documents a 5.5-minute processing limit per load-balanced request.

[Runpod GitHub setup](https://docs.runpod.io/serverless/workers/github-integration) · [Cached models](https://docs.runpod.io/serverless/endpoints/model-caching) · [Load balancing and timeouts](https://docs.runpod.io/serverless/load-balancing/overview)

## Run on a local B300

On a Linux x86-64 host with a compatible NVIDIA driver, Docker and NVIDIA Container Toolkit, use the same worker with a mounted checkpoint. The Hugging Face CLI downloads a specific verified revision.

```bash
git clone https://github.com/mrgizmo212/step5-preview-exl3-release.git
cd step5-preview-exl3-release
hf download TTGAI/Step-5-Preview-EXL3 \
  --revision 1a9c3d8da47d8b681a31be5072a60fa5c3f0284d \
  --local-dir ./checkpoint
docker build --platform linux/amd64 -f serving/runpod/Dockerfile -t ttg-step5-exl3 \
  https://github.com/mrgizmo212/step5-preview-exl3-release.git
docker run --rm --gpus '"device=0"' --ipc=host -p 127.0.0.1:8000:8000 \
  -v "$PWD/checkpoint:/models/step5:ro" -e STEP5_CHECKPOINT=/models/step5 ttg-step5-exl3
```

The local API is available at `http://127.0.0.1:8000/v1` once the engine is ready. The API model name in our worker is `step5-preview-exl3`.

For an existing Python 3.12 Linux x86-64 serving environment, these commands install the plugin and launch the same worker. Run them from the cloned repository with the checkpoint downloaded as above.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install --extra-index-url https://download.pytorch.org/whl/cu132 \
  'https://wheels.vllm.ai/94e09ea83c2bc6fcdf169fe80694dfb9b97f14c1/vllm-0.34.1rc1.dev353%2Bg94e09ea83-cp38-abi3-manylinux_2_28_x86_64.whl'
echo '07d0f3dcf6ea2fd26769b3ac40a21db6a2217b9d3ba256ea91ffc15909219775  serving/ttg_step5_vllm-0.1.0-py3-none-any.whl' | sha256sum -c -
python -m pip install --no-deps ./serving/ttg_step5_vllm-0.1.0-py3-none-any.whl
VLLM_PLUGINS=step5_exl3 STEP5_CHECKPOINT="$PWD/checkpoint" python serving/runpod/worker.py
```

## 96 GB workstation recipe

We sized this configuration for a single 96 GB GPU with expert offload. **The RTX PRO 6000 Blackwell uses SM120. Our pinned vLLM build rejects SM120 in Step-5’s native sparse attention. That card needs a compatible attention backend before it can generate with this release.** We have yet to establish the smallest GPU that generates end to end.

| Component | Proposed 96 GB configuration |
| --- | --- |
| GPU | 1 × 96 GB. Keep the main network and 16 of 88 routed expert banks on the GPU. |
| System RAM | 256 GB. Keep the final 72 expert banks in pinned host memory. Their checkpoint files total 130.59 GB. |
| CPU and link | A modern x86-64 CPU with 16 or more physical cores and a full-bandwidth PCIe x16 link to the GPU. The CPU stages the selected experts. The GPU runs their matrix operations. |
| Storage | At least 250 GB free on NVMe for the checkpoint and working space, plus room for the container image. |
| Initial serving settings | `STEP5_EXL3_HOST_LAYERS=72`, `STEP5_MAX_MODEL_LEN=8192`, `STEP5_MAX_NUM_SEQS=1`, `STEP5_PREFILL_CHUNK=512`, `STEP5_MTP_TOKENS=0`. |

The remaining checkpoint files total **53.08 GB on disk**. Reconstructed BF16 projections, active expert transfers, the KV cache and runtime buffers require additional VRAM. The CPU and RAM choices above are planning estimates. Hardware throughput and peak memory on a 96 GB system are unmeasured.

[Verified weight manifest](https://huggingface.co/TTGAI/Step-5-Preview-EXL3/blob/1a9c3d8da47d8b681a31be5072a60fa5c3f0284d/weight-checksums.json) · [Pinned vLLM hardware check](https://github.com/vllm-project/vllm/blob/94e09ea83c2bc6fcdf169fe80694dfb9b97f14c1/vllm/models/step5/nvidia/sparse_attention.py#L1116-L1127) · [NVIDIA GPU capabilities](https://developer.nvidia.com/cuda/gpus)
