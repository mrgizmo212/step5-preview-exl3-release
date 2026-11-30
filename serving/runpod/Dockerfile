FROM nvidia/cuda:13.2.0-devel-ubuntu24.04

RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
        ca-certificates python3 python3-dev python3-venv build-essential git libnuma1 libgl1 ffmpeg \
    && rm -rf /var/lib/apt/lists/* \
    && python3 -m venv /opt/step5

ENV PATH="/opt/step5/bin:${PATH}"
ARG VLLM_WHEEL=https://wheels.vllm.ai/94e09ea83c2bc6fcdf169fe80694dfb9b97f14c1/vllm-0.34.1rc1.dev353%2Bg94e09ea83-cp38-abi3-manylinux_2_28_x86_64.whl
RUN python -m pip install --no-cache-dir --upgrade pip \
    && python -m pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cu132 "${VLLM_WHEEL}"

COPY serving/ttg_step5_vllm-0.1.0-py3-none-any.whl /tmp/
RUN echo "07d0f3dcf6ea2fd26769b3ac40a21db6a2217b9d3ba256ea91ffc15909219775  /tmp/ttg_step5_vllm-0.1.0-py3-none-any.whl" | sha256sum -c - \
    && python -m pip install --no-deps /tmp/ttg_step5_vllm-0.1.0-py3-none-any.whl \
    && python -m pip check
COPY serving/runpod/worker.py /opt/ttg/worker.py

ENV VLLM_PLUGINS=step5_exl3 PORT=8000 PORT_HEALTH=8000 HEALTH_CHECK_PATH=/health \
    STEP5_MAX_MODEL_LEN=8192 STEP5_MAX_NUM_SEQS=1 STEP5_PREFILL_CHUNK=4096 \
    STEP5_EXL3_HOST_LAYERS=0 STEP5_MTP_TOKENS=0
EXPOSE 8000
ENTRYPOINT ["python", "/opt/ttg/worker.py"]
