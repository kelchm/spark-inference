# Adapted from recipes/glm53-mia/Dockerfile and MiaAI-Lab/Muse-Glimmer-1.5-DGX-Spark zig/Dockerfile (Apache-2.0; see NOTICE).
# recipe.json supplies digest-pinned CUDA 13.3 bases, the toolchain, and the Spark CPU target; any ARM64 builder works.
# Single-GPU lane: omits the NCCL wheel override, libibverbs, and rdma-core stages.
# Changes from the kit: the engine is a kelchm/TensorFold commit that already carries the kit's patch as a commit, so
# nothing is patched here; immutable base arguments; pinned source-built libjpeg-turbo 3.1.4.1 and libwebp 1.6.0 beside
# the server for --vision; pinned kit chat_template.jinja verified by SHA-256; TF_MEMPOOL_WARM_MIB=0 instead of the
# kit's 14336 (verified on k8s-prod-spark-2); shared runtime/ contract (spark.runtime.contract=v1) baked in with
# single-GPU Muse-Glimmer-1.5 defaults (note that runtime/contract.py also supplies its default --kv-cache fp8,
# --reasoning-effort xhigh, --top-k 20, --thinking, --dashboard, and --prompt-cache-gib 6 unless overridden); OCI
# labels naming the engine, kit, and recipe commits.
ARG BASE_IMAGE
ARG RUNTIME_IMAGE

# ---------------------------------------------------------------------------------------------------------------------
# Toolchain: CUDA devel (nvcc 13.3, g++ 13 as nvcc's host compiler) plus git/curl/cmake/nasm and Zig.
FROM ${BASE_IMAGE} AS toolchain
ARG ZIG_VERSION=0.17.0
ARG ZIG_SHA256
ARG ZIG_ARCH=aarch64
ARG ZIG_URL=https://ziglang.org/download/${ZIG_VERSION}/zig-${ZIG_ARCH}-linux-${ZIG_VERSION}.tar.xz
SHELL ["/bin/bash", "-o", "pipefail", "-c"]
ENV DEBIAN_FRONTEND=noninteractive LC_ALL=C.UTF-8
RUN apt-get update \
 && apt-get install -y --no-install-recommends ca-certificates curl git xz-utils cmake nasm \
 && rm -rf /var/lib/apt/lists/*
RUN test -n "${ZIG_SHA256}" || { echo "ZIG_SHA256 build arg is required" >&2; exit 1; } \
 && curl -fsSL --retry 3 -o /tmp/zig.tar.xz "${ZIG_URL}" \
 && echo "${ZIG_SHA256}  /tmp/zig.tar.xz" | sha256sum -c - \
 && mkdir -p /opt/zig \
 && tar -xJf /tmp/zig.tar.xz -C /opt/zig --strip-components=1 \
 && rm /tmp/zig.tar.xz \
 && ln -s /opt/zig/zig /usr/local/bin/zig \
 && test "$(zig version)" = "${ZIG_VERSION}"

# ---------------------------------------------------------------------------------------------------------------------
# Pinned image decoders for --vision: the server refuses JPEG/WebP inputs unless it finds exactly libjpeg-turbo
# 3.1.4.1 and libwebp 1.6.0 (zig/src/core/picture/{jpeg,webp}.zig); Ubuntu's packages are other releases.
# They are installed in lib/ beside the server, where it looks first. PNG needs no library.
# Both build from source on aarch64; libjpeg-turbo uses its own NEON paths there and never calls nasm.
FROM toolchain AS codecs
ARG JPEG_TURBO_VERSION=3.1.4.1
ARG JPEG_TURBO_SHA256=ecae8008e2cc9ade2f2c1bb9d5e6d4fb73e7c433866a056bd82980741571a022
ARG WEBP_VERSION=1.6.0
ARG WEBP_SHA256=e4ab7009bf0629fd11982d4c2aa83964cf244cffba7347ecd39019a9e38c4564
WORKDIR /build
RUN curl -fsSL --retry 3 -o jpeg.tar.gz \
      "https://github.com/libjpeg-turbo/libjpeg-turbo/releases/download/${JPEG_TURBO_VERSION}/libjpeg-turbo-${JPEG_TURBO_VERSION}.tar.gz" \
 && echo "${JPEG_TURBO_SHA256}  jpeg.tar.gz" | sha256sum -c - \
 && mkdir jpeg && tar -xzf jpeg.tar.gz -C jpeg --strip-components=1 \
 && cmake -S jpeg -B jpeg/out -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX=/codecs -DCMAKE_INSTALL_LIBDIR=lib \
      -DENABLE_SHARED=ON -DENABLE_STATIC=OFF -DWITH_TURBOJPEG=ON -DWITH_JAVA=OFF -DWITH_TOOLS=OFF -DWITH_TESTS=OFF \
 && cmake --build jpeg/out -j"$(nproc)" --target turbojpeg \
 && install -D -m 0755 "$(readlink -f jpeg/out/libturbojpeg.so.0)" /codecs/lib/libturbojpeg.so.0 \
 && install -D -m 0644 jpeg/LICENSE.md /codecs/LICENSES/libjpeg-turbo-LICENSE.md
RUN curl -fsSL --retry 3 -o webp.tar.gz \
      "https://storage.googleapis.com/downloads.webmproject.org/releases/webp/libwebp-${WEBP_VERSION}.tar.gz" \
 && echo "${WEBP_SHA256}  webp.tar.gz" | sha256sum -c - \
 && mkdir webp && tar -xzf webp.tar.gz -C webp --strip-components=1 \
 && cmake -S webp -B webp/out -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON \
      -DWEBP_BUILD_ANIM_UTILS=OFF -DWEBP_BUILD_CWEBP=OFF -DWEBP_BUILD_DWEBP=OFF -DWEBP_BUILD_GIF2WEBP=OFF \
      -DWEBP_BUILD_IMG2WEBP=OFF -DWEBP_BUILD_VWEBP=OFF -DWEBP_BUILD_WEBPINFO=OFF -DWEBP_BUILD_WEBPMUX=OFF \
      -DWEBP_BUILD_EXTRAS=OFF -DWEBP_BUILD_LIBWEBPMUX=OFF \
 && cmake --build webp/out -j"$(nproc)" --target webpdecoder \
 && install -D -m 0755 "$(readlink -f webp/out/libwebpdecoder.so.3)" /codecs/lib/libwebpdecoder.so.3 \
 && install -D -m 0644 webp/COPYING /codecs/LICENSES/libwebp-COPYING \
 && ldd /codecs/lib/libturbojpeg.so.0 /codecs/lib/libwebpdecoder.so.3

# ---------------------------------------------------------------------------------------------------------------------
# Engine build: TensorFold at TF_REF, kernels for SM only.
FROM toolchain AS build
ARG XGRAMMAR_REPO=https://github.com/mlc-ai/xgrammar.git
ARG XGRAMMAR_TAG=v0.2.8
ARG XGRAMMAR_COMMIT=97787376faee5ed8466cfad57c99855e4ce2f6aa
RUN git clone -q --depth 1 --branch "${XGRAMMAR_TAG}" --recurse-submodules "${XGRAMMAR_REPO}" /src/xgrammar \
 && test "$(git -C /src/xgrammar rev-parse HEAD)" = "${XGRAMMAR_COMMIT}" \
 && test "$(git -C /src/xgrammar describe --tags --exact-match)" = "${XGRAMMAR_TAG}"

ARG TF_REPO=https://github.com/kelchm/TensorFold.git
ARG TF_REF
WORKDIR /src/tensorfold
RUN [[ "${TF_REF}" =~ ^[0-9a-f]{40}$ ]] || { echo "TF_REF must be a full commit SHA" >&2; exit 1; } \
 && git init -q . \
 && git remote add origin "${TF_REPO}" \
 && git fetch -q --depth 1 origin "${TF_REF}" \
 && git checkout -q --detach FETCH_HEAD \
 && commit="$(git rev-parse HEAD)" \
 && if [[ "${commit}" != "${TF_REF}" ]]; then echo "fetched ${commit}, expected ${TF_REF}" >&2; exit 1; fi \
 && echo "TensorFold ${TF_REPO} ${TF_REF} -> ${commit}"

ARG ZIG_VERSION=0.17.0
ARG SM=121
ARG ZIG_CPU
ARG ZIG_JOBS=
ARG STRIP=false
# Server-only default for this single-GPU lane; pass TOOLS=1 to also build the CUDA dev CLI and GPU tests.
ARG TOOLS=0
ARG PREFIX=/opt/tensorfold
RUN --mount=type=cache,id=tensorfold-zig-global,target=/root/.cache/zig \
    test "$(cat .zig-version)" = "${ZIG_VERSION}" \
      || { echo "TensorFold needs Zig $(cat .zig-version), ZIG_VERSION=${ZIG_VERSION}" >&2; exit 1; } \
 && steps="native grammar" && if [[ "${TOOLS}" == 1 ]]; then steps="install ${steps}"; fi \
 && start=${SECONDS} \
 && zig build ${steps} --prefix "${PREFIX}" --summary failures \
      ${ZIG_JOBS:+-j${ZIG_JOBS}} -Doptimize=fast -Dcpu="${ZIG_CPU}" -Dstrip="${STRIP}" \
      -Dnvcc=/usr/local/cuda/bin/nvcc -Dsm="${SM}" -Dxgrammar=/src/xgrammar \
 && echo "zig build ${steps}: $((SECONDS - start)) s" \
 && rm -f "${PREFIX}"/bin/tf-qwen35-* \
 && test -x "${PREFIX}/native/bin/tensorfold-native"

ARG KIT_REPO
ARG KIT_REV
ARG CHAT_TEMPLATE_SHA256=0b66bc19f111de0b4033ac0efe2c33dd59f61a65721c6cabf6144ab2077a51db
RUN [[ -n "${KIT_REPO}" && -n "${KIT_REV}" && -n "${CHAT_TEMPLATE_SHA256}" ]] \
      || { echo "KIT_REPO, KIT_REV and CHAT_TEMPLATE_SHA256 are required" >&2; exit 1; } \
 && mkdir -p "${PREFIX}/share" \
 && curl -fsSL --retry 3 -o "${PREFIX}/share/chat_template.jinja" \
      "https://raw.githubusercontent.com/${KIT_REPO}/${KIT_REV}/scripts/chat_template.jinja" \
 && echo "${CHAT_TEMPLATE_SHA256}  ${PREFIX}/share/chat_template.jinja" | sha256sum -c - \
 && chmod 0644 "${PREFIX}/share/chat_template.jinja"

COPY --from=codecs /codecs/lib/ ${PREFIX}/native/lib/
COPY --from=codecs /codecs/LICENSES/ ${PREFIX}/LICENSES/
RUN shopt -s nullglob \
 && mkdir -p "${PREFIX}/LICENSES/tensorfold" \
 && cp -r LICENSE NOTICE THIRD_PARTY_NOTICES.md LICENSES "${PREFIX}/LICENSES/tensorfold/" \
 && cp /src/xgrammar/LICENSE "${PREFIX}/LICENSES/xgrammar-Apache-2.0.txt" \
 && cp /src/xgrammar/NOTICE "${PREFIX}/LICENSES/xgrammar-NOTICE.txt" \
 && cp /src/xgrammar/3rdparty/dlpack/LICENSE "${PREFIX}/LICENSES/dlpack-Apache-2.0.txt" \
 && cp -r packaging/kits "${PREFIX}/LICENSES/kits" \
 && { echo "tf_repo=${TF_REPO}"; echo "tf_commit=$(git rev-parse HEAD)"; \
      echo "tf_version=$(sed -n 's/^[[:space:]]*\.version = "\([^"]*\)".*/\1/p' build.zig.zon)"; \
      echo "zig=${ZIG_VERSION} cpu=${ZIG_CPU} sm=${SM} optimize=fast strip=${STRIP}"; \
      echo "arch=$(uname -m)"; \
      echo "nvcc=$(nvcc --version | grep -o 'V[0-9][0-9.]*' | head -1)"; echo "xgrammar=${XGRAMMAR_TAG} ${XGRAMMAR_COMMIT}"; \
      echo "chat_template_sha256=${CHAT_TEMPLATE_SHA256}"; \
    } > "${PREFIX}/BUILD-INFO" \
 && cat "${PREFIX}/BUILD-INFO"

# ---------------------------------------------------------------------------------------------------------------------
# Runtime: CUDA 13.3 runtime image plus Python for the shared runtime contract.
# Single-GPU lane: no NCCL wheel override, libibverbs, or rdma-core.
# libcuda.so.1 and libnvidia-ml.so.1 come from the host driver through the NVIDIA container runtime.
FROM ${RUNTIME_IMAGE} AS runtime
SHELL ["/bin/bash", "-o", "pipefail", "-c"]
ENV DEBIAN_FRONTEND=noninteractive LC_ALL=C.UTF-8
ARG PREFIX=/opt/tensorfold
ARG TF_REPO=https://github.com/kelchm/TensorFold.git
ARG TF_REF
ARG RECIPE_COMMIT=unknown
ARG RECIPE_LANE
ARG KIT_REPO
ARG KIT_REV
ARG KIT_SERIES_SHA256
ARG SM=121
ARG ZIG_VERSION=0.17.0
RUN [[ -n "${RECIPE_LANE}" && -n "${KIT_REPO}" && -n "${KIT_REV}" && -n "${KIT_SERIES_SHA256}" ]] \
      || { echo "RECIPE_LANE, KIT_REPO, KIT_REV and KIT_SERIES_SHA256 are required" >&2; exit 1; } \
 && apt-get update \
 && apt-get install -y --no-install-recommends python3 \
 && rm -rf /var/lib/apt/lists/*
COPY --from=build ${PREFIX}/ ${PREFIX}/
# `tensorfold` is the server too, as upstream's packaging links it; the CUDA dev CLI (when TOOLS=1) is `tensorfold-cuda`.
RUN shopt -s nullglob \
 && ldconfig \
 && ln -s "${PREFIX}/native/bin/tensorfold-native" /usr/local/bin/tensorfold-native \
 && ln -s "${PREFIX}/native/bin/tensorfold-native" /usr/local/bin/tensorfold \
 && for exe in "${PREFIX}"/bin/*; do \
      name="${exe##*/}"; [[ "${name}" == tensorfold ]] && name=tensorfold-cuda; ln -s "${exe}" "/usr/local/bin/${name}"; \
    done \
 && test -x "${PREFIX}/native/bin/tensorfold-native" \
 && test -f "${PREFIX}/share/chat_template.jinja" \
 && ldd_out="$(ldd "${PREFIX}/native/bin/tensorfold-native")" \
 && echo "${ldd_out}" \
 && if echo "${ldd_out}" | grep 'not found' | grep -vqE 'libcuda\.so\.1|libnvidia-ml\.so\.1'; then \
      echo "unresolved runtime library in tensorfold-native" >&2; exit 1; \
    fi \
 && codec_ldd="$(ldd "${PREFIX}"/native/lib/lib{turbojpeg.so.0,webpdecoder.so.3})" \
 && echo "${codec_ldd}" \
 && if echo "${codec_ldd}" | grep -q 'not found'; then \
      echo "unresolved runtime library in vision codecs" >&2; exit 1; \
    fi
# Shared container runtime contract: PID-1 entrypoint, MemGuard, and health probe (including idle-unload support).
COPY runtime/ /opt/spark-inference/runtime/
ENV PYTHONPATH=/opt/spark-inference
# Single-GPU Muse-Glimmer-1.5 defaults verified on k8s-prod-spark-2.
# GLM_LEARN_ENABLED=0 disables the GLM conversation disk store; deployments pass MODEL_PATH, DRAFTER, and optional
# IDLE_UNLOAD / API_KEY_FILE / PROMPT_CACHE_GIB overrides.
ENV WORLD_SIZE=1 \
    RANK=0 \
    GLM_LEARN_ENABLED=0 \
    SERVED_NAME=Muse-Glimmer-1.5 \
    PARALLEL=8 \
    MAX_TOKENS=262144 \
    VISION_MAX_IMAGES=50 \
    VISION_IMAGE_TOKENS=65536 \
    VISION_VIDEO_TOKENS=32768 \
    VISION_MAX_IMAGE_BYTES=67108864 \
    CHAT_TEMPLATE=/opt/tensorfold/share/chat_template.jinja \
    TF_MEMPOOL_WARM_MIB=0 \
    TF_MG_KV_FP8=1 \
    TF_MG_BUCKET_SNAP=1 \
    TF_QMMF_PDL=1 \
    TF_SSE_PACE=1
RUN printf '#!/bin/sh\nexec python3 -m runtime.entrypoint "$@"\n' > /usr/local/bin/tensorfold-entrypoint \
 && printf '#!/bin/sh\nexec python3 -m runtime.health "$@"\n' > /usr/local/bin/tensorfold-health \
 && chmod 0755 /usr/local/bin/tensorfold-entrypoint /usr/local/bin/tensorfold-health \
 && /usr/local/bin/tensorfold-entrypoint --help > /dev/null \
 && /usr/local/bin/tensorfold-health --help > /dev/null \
 && WORLD_SIZE=1 RANK=0 MODEL_PATH=/tmp/model DRAFTER=/tmp/drafter \
      /usr/local/bin/tensorfold-entrypoint --dry-run > /dev/null
LABEL org.opencontainers.image.source="https://github.com/kelchm/spark-inference" \
      org.opencontainers.image.revision="${RECIPE_COMMIT}" \
      org.opencontainers.image.licenses="Apache-2.0" \
      org.opencontainers.image.description="TensorFold native engine for Muse-Glimmer-1.5 on DGX Spark (single GPU)" \
      recipe.lane="${RECIPE_LANE}" \
      recipe.path="recipes/${RECIPE_LANE}/recipe.json" \
      spark.runtime.contract="v1" \
      tf.repo="${TF_REPO}" \
      tf.ref="${TF_REF}" \
      tf.kit.repo="${KIT_REPO}" \
      tf.kit.rev="${KIT_REV}" \
      tf.kit.series_sha256="${KIT_SERIES_SHA256}" \
      tf.engine="zig" \
      tf.sm="${SM}" \
      tf.zig="${ZIG_VERSION}"
WORKDIR /workspace
CMD ["/usr/local/bin/tensorfold-entrypoint"]
