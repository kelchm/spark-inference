# GLM-5.3-Flash on two DGX Sparks

The engine is [`deploy/glm53-mia`](https://github.com/kelchm/TensorFold/tree/deploy/glm53-mia) in kelchm/TensorFold: TensorFold `81de26f6` with [MiaAI-Lab/GLM-5.3-Flash-1210-DGX-Spark](https://github.com/MiaAI-Lab/GLM-5.3-Flash-1210-DGX-Spark) imported as commits (96 patches at `ccfc2be`, authors preserved, kit notices under `packaging/kits/`). The kit adds `mul1` EXL3 alongside `mcg`, native EXL3 dense/attention/`lm_head`, and TP=2 FP8 tensor-core kernels. It carries no changes of our own. [recipe.json](recipe.json) pins the exact engine commit, the kit, base images and toolchain, which the image build uses, and the weights and drafter revisions, which the build does not use: they are what a deployment of this image must load, and qualification receipts name them.

Earlier releases of this lane followed Mia's 1104 kit (`GLM-5.3-Flash-DGX-Sparks-1104`, 110 patches on `f350cd3e`); their engine commits stay reachable through their `release/<release>` tags.

## Runtime contract

The image bakes the shared [runtime/](../../runtime/) contract (`spark.runtime.contract=v1`): `tensorfold-entrypoint` is the default command, and `tensorfold-health` gives leader and worker probes. Two defaults are set in the image because of this engine's base:

- `TF_TP_LAUNCH_STYLE=legacy`. TensorFold `81de26f6` predates `--tp`/`--rank`/`--master`; ranks come from `TF_GLM_RANK`/`TF_GLM_WORLD`, which the entrypoint sets, plus `NCCL_COMM_ID`.
- `GLM_LEARN_ENABLED=0`. The kit's GLM CUDA path has no conversation disk image (glm53-kelchm's port of one conflicts in 19 files on this base), so `--learn-conversations` is off and no `GLM_LEARN_DIR` is needed. Do not turn it on for this lane.

Everything else (memory reserve, prompt cache, `TF_GLM_*` and `TF_EXTRA_EOS`, RoCE HCAs, `NCCL_SOCKET_IFNAME`, `--api-key-file` through `EXTRA_ARGS`) passes through the contract as for glm53-kelchm. The JPEG/WebP decoders sit beside the server, so a deployment needs no `LD_LIBRARY_PATH`. Video input is not built.

## Intended settings

The k8s-prod TP=2 profile measured on the Sparks: `Mia-AiLab/GLM-5.3-Flash-EXL3-2.5bpw` with the DFlash2 drafter at 4 bits, `KV_CACHE=fp8`, `TF_KV_PAGES=on`, `PARALLEL=6`, `PROMPT_CACHE_GIB=10`, `TENSORFOLD_MEMORY_RESERVE_GIB=36`, `TF_GLM_DENSE_BITS=8`, `TF_GLM_HEAD_BITS=16`, `TF_GLM_ABSORB_MMA=1`, `TF_GLM_L2PF=1`, `TF_GLM_L2PF_SITES=nfo`, `TF_EXTRA_EOS=<|assistant|>`, thinking kept (`TF_GLM_CLEAR_THINKING=0`).

## Not yet qualified

A built image proves only that it builds. The measurements behind the settings above came from a locally built binary of the same kit inside a glm53-kelchm container; this image must pass its own qualification on the Sparks before home-lab pins it.

## Updating the kit

Import a new kit revision into a new branch with [tools/kit_import.py](../../tools/kit_import.py), passing `--series-sha256` with the digest you expect, compare it with the current branch using `git range-diff`, then point `recipe.json` at the result. The import is reproducible: the same kit, base and committer give the same commit SHAs, so anyone can re-run it into a scratch branch and check it against `engine.commit`. For this branch:

```sh
tools/kit_import.py --repo ../TensorFold --kit ../GLM-5.3-Flash-1210-DGX-Spark \
  --kit-repo MiaAI-Lab/GLM-5.3-Flash-1210-DGX-Spark --base 81de26f649677aa72ae0034d4af6e010cd947038 \
  --branch check/glm53-mia --notices packaging/kits/glm-5.3-flash-1210-dgx-spark \
  --default-author 'MiaAI Lab <83042094+MiaAI-Lab@users.noreply.github.com>' \
  --series-sha256 59710a55aa7f362d9e0a816ae0d2250741a5d420a156b93eb7dab10550400e1a
git -C ../TensorFold rev-parse check/glm53-mia   # 2ddf8ee96198fc3309a8f1d02faf6c674b998cef
```

Commit SHAs include the committer, so `2ddf8ee9` reproduces only when `user.name` and `user.email` in the engine checkout are those `deploy/glm53-mia` was imported with: Matthew Kelch <172301+kelchm@users.noreply.github.com>. Under any other identity, compare the tree (`git rev-parse check/glm53-mia^{tree}`) and the authors instead.

Rebasing the kit onto a newer upstream (for example `v1.4.5`) is not a kit update: on `v1.4.5`, 91 of the 96 patches conflict. Wait for Mia's next kit instead.
