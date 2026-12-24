# Muse-Glimmer-1.5 on one DGX Spark

The engine is [`deploy/glimmer15-mia`](https://github.com/kelchm/TensorFold/tree/deploy/glimmer15-mia) in kelchm/TensorFold: TensorFold `7436b454` with [MiaAI-Lab/Muse-Glimmer-1.5-DGX-Spark](https://github.com/MiaAI-Lab/Muse-Glimmer-1.5-DGX-Spark) imported as commits (1 patch in `zig/patches-upstream` at `85b03b3`, authors preserved, kit notices under `packaging/kits/muse-glimmer-1.5-dgx-spark/`). It carries four commits on top of the kit—three to keep shared decode rounds within Muse Glimmer 1.5's 64 rows: a `decode_rows` cap of 64 (retired when the kit takes a cap; if it takes the slicing in its PR 6 instead, measure both and choose one), a past-64-row backstop that drops the fused non-finite flags and refuses `mma4`-swizzled weights (retired only when the kit has both its PR 3 and PR 6, or equivalents), and a bound keeping tools draft hints within a shared round's free rows (fixed upstream in `ashhart/TensorFold#11568`, so it retires when the lane moves to a base containing `a420eb8d41`; a kit update does not retire it)—plus one unrelated commit that frees an eviction save's two 4 MiB handoff chunks (retired when the lane moves to an upstream base containing `ashhart/TensorFold#11607`). [recipe.json](recipe.json) pins the exact engine commit, kit, base images, toolchain, target weights (`meta-models/Muse-Glimmer-1.5-30B-NVFP4`), and assistant drafter (`meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant`).

## Single-GPU image

This lane serves on one DGX Spark (`WORLD_SIZE=1`, `RANK=0`), so the Dockerfile omits the NCCL wheel override, `libibverbs`, and `rdma-core` stages used by the TP=2 GLM lanes. It builds `tensorfold-native` and `libtfgrammar.so` (xgrammar `v0.2.8`) for `sm_121`, installs source-built `libjpeg-turbo 3.1.4.1` and `libwebp 1.6.0` beside the server for `--vision`, and fetches the pinned kit `scripts/chat_template.jinja` verified by SHA-256 (`0b66bc19f111de0b4033ac0efe2c33dd59f61a65721c6cabf6144ab2077a51db`) into `/opt/tensorfold/share/chat_template.jinja`.

## Runtime contract

The image bakes the shared [runtime/](../../runtime/) contract (`spark.runtime.contract=v1`): `tensorfold-entrypoint` is the default command, and `tensorfold-health` runs readiness and liveness probes. Baked defaults:

- `WORLD_SIZE=1`, `RANK=0` (single GPU; RDMA/RoCE stays off)
- `GLM_LEARN_ENABLED=0` (GLM conversation disk store off)
- `SERVED_NAME=Muse-Glimmer-1.5`, `PARALLEL=8`, `MAX_TOKENS=262144`
- `VISION_MAX_IMAGES=50`, `VISION_IMAGE_TOKENS=65536`, `VISION_VIDEO_TOKENS=32768`, `VISION_MAX_IMAGE_BYTES=67108864`
- `CHAT_TEMPLATE=/opt/tensorfold/share/chat_template.jinja` (deployments can override `CHAT_TEMPLATE`)
- `TF_MEMPOOL_WARM_MIB=0`, `TF_MG_KV_FP8=1`, `TF_MG_BUCKET_SNAP=1`, `TF_QMMF_PDL=1`, `TF_SSE_PACE=1`

Deployments supply `MODEL_PATH`, `DRAFTER`, and optional `PROMPT_CACHE_GIB`, `IDLE_UNLOAD`, and `API_KEY_FILE`. Note that `runtime/contract.py` also applies its defaults (`KV_CACHE=fp8`, `REASONING_EFFORT=xhigh`, `TOP_K=20`, `THINKING_ENABLED=1`, `DASHBOARD_ENABLED=1`, `PROMPT_CACHE_GIB=6`) unless overridden, and `TF_MEMPOOL_WARM_MIB` is set to `0` (the kit uses `14336`).

### Idle-unload probes

When `IDLE_UNLOAD` is set to a positive integer (seconds), `tensorfold-native` unloads the model after idle. While unloaded, `GET /health` returns **HTTP 503** (`{"status": "unavailable"}`) and `GET /v1/models` returns **HTTP 200** without waking the model. Because TensorFold also emits bare `503 {"status": "unavailable"}` for unhealthy states without a failure string (in both open and keyed mode), `tensorfold-health` only treats a `503` as sleeping when `IDLE_UNLOAD > 0` (or explicit `--allow-idle-unload`) **and** `GET /v1/load` returns `HTTP 200` with `"parked": true`, followed by `GET /v1/models` returning `HTTP 200` with a non-empty model list matching `--model`/`--context`/`--efforts` when supplied. It reports `sleeping: true` and exits `0` without waking the engine. Connection failures, `503` responses containing an `"error"` field, `parked: false` (or unauthorized `/v1/load` responses when `--api-key-file` is set without `--metrics-open`), `503` on `/v1/models`, and empty model lists all fail closed.

### Shutdown & MemGuard grace

`tensorfold-native` exited cleanly in `1.31 s` on `SIGTERM` during live evaluation on `k8s-prod-spark-2`. The entrypoint defaults already provide `SHUTDOWN_GRACE_SECONDS=45` and `MEMGUARD_STOP_GRACE_SECONDS=10` before escalating to `SIGKILL`.

## Not yet qualified

A built image proves only that it builds. This image must pass its own qualification on the Sparks before home-lab pins it.

## Updating the kit

Import a new kit revision into a new branch with [tools/kit_import.py](../../tools/kit_import.py):

```sh
tools/kit_import.py --repo ../TensorFold --kit ../Muse-Glimmer-1.5-DGX-Spark \
  --kit-repo MiaAI-Lab/Muse-Glimmer-1.5-DGX-Spark --patches-dir zig/patches-upstream \
  --base 7436b454110b83aca95f830a3383b5ad81c149c8 \
  --branch check/glimmer15-mia --notices packaging/kits/muse-glimmer-1.5-dgx-spark \
  --default-author 'MiaAI Lab <83042094+MiaAI-Lab@users.noreply.github.com>' \
  --series-sha256 541ea17fae349994e1a88aee621b062490d9ff246a03a142659ad5960d850fb0
```
