# syntax=docker/dockerfile:1@sha256:572cebbc2b15e6f84c077742952674889cb63cd5e9b80abdffcbe587b6f19183
# Adapted from MiaAI-Lab/GLM-5.3-Flash-DGX-Sparks-1104 docker/Dockerfile (Apache-2.0; see NOTICE), by way of
# recipes/glm53-mia/Dockerfile, which it follows step for step.
# recipe.json supplies digest-pinned bases, the toolchain and the Spark CPU target; any ARM64 builder works.
# Changes from the kit: the engine is a kelchm/TensorFold commit (here upstream TensorFold plus the recipe's carries,
# with no kit), so nothing is patched here; immutable base arguments; baked shared runtime/ contract (PID-1 supervisor,
# Rank-1 SIGTERM flush, MemGuard, readiness probe, 3-way mounts, parameterized RDMA); optional prebuilt -Dfatbins and
# -Dtp-fatbin build paths alongside single-SM GB10 (-Dsm=121); no video stage (WITH_VIDEO is off in the kit too); no
# execution of Spark CPU binaries during the build; OCI labels naming the engine and recipe commits.
# Changes from glm53-mia's: the kit arguments are optional. Without a kit they are all empty and the tf.kit.* labels
# are empty. Kit notices under packaging/kits are copied whenever the engine has them, and required only with a kit;
# tools/check_recipe.py requires them of an engine whose carries adapt a kit's patches.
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
# libibverbs-dev is not linked (roce.zig dlopens libibverbs), but its presence keeps a verbs-aware build option honest.
RUN apt-get update \
 && apt-get install -y --no-install-recommends ca-certificates curl git xz-utils cmake nasm libibverbs-dev \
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
# Default empty stage for optional prebuilt fatbins; callers override via `--build-context prebuilt-fatbins=<dir>`.
FROM toolchain AS prebuilt-fatbins-seed
RUN mkdir -p /empty

FROM scratch AS prebuilt-fatbins
COPY --from=prebuilt-fatbins-seed /empty /

# ---------------------------------------------------------------------------------------------------------------------
# Engine build: TensorFold at TF_REF, kernels for SM only (default SM=121 for GB10) or prebuilt -Dfatbins/-Dtp-fatbin.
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
# Optional prebuilt kernel fatbins (mounted via `--build-context prebuilt-fatbins=<dir>`):
#   USE_PREBUILT_FATBINS=1    -> pass -Dfatbins=/mnt/fatbins instead of compiling kernels with -Dnvcc -Dsm=<SM>
#   USE_PREBUILT_TP_FATBIN=1  -> pass -Dtp-fatbin=/mnt/fatbins/tp_mailbox.fatbin
#   TP_NVCC=1                 -> pass -Dtp-nvcc=/usr/local/cuda/bin/nvcc when not using a prebuilt TP fatbin
ARG USE_PREBUILT_FATBINS=0
ARG USE_PREBUILT_TP_FATBIN=0
ARG TP_NVCC=0
# TOOLS=1 adds `zig build install`: the CUDA dev CLI (bin/tensorfold: run, digest, kl, ...), tf-cuda-test (GPU kernel
# suites, including `roce-gather`, which checks this pair's RoCE all-gather against NCCL's), tf-tp-test and
# tf-tp-watch-check. It costs ~4 more minutes (tf-cuda-test is the longest Zig compile).
ARG TOOLS=1
ARG PREFIX=/opt/tensorfold
# Every nvcc build compiles all kernels and executables again unless prebuilt fatbins are supplied: upstream's build
# runs `nvcc --version` as a side-effect step whose output feeds every fatbin's cache key, so Zig's cache never hits
# across invocations. Only Zig's global cache (build runner, compiler_rt, libc++) is kept in a BuildKit cache mount.
RUN --mount=type=cache,id=tensorfold-zig-global,target=/root/.cache/zig \
    --mount=type=bind,from=prebuilt-fatbins,source=/,target=/mnt/fatbins \
    test "$(cat .zig-version)" = "${ZIG_VERSION}" \
      || { echo "TensorFold needs Zig $(cat .zig-version), ZIG_VERSION=${ZIG_VERSION}" >&2; exit 1; } \
 && steps="native grammar" && if [[ "${TOOLS}" == 1 ]]; then steps="install ${steps}"; fi \
 && cuda_flags=() \
 && if [[ "${USE_PREBUILT_FATBINS}" == 1 ]]; then \
      shopt -s nullglob; fatbins=(/mnt/fatbins/*.fatbin); \
      test ${#fatbins[@]} -gt 0 || { echo "USE_PREBUILT_FATBINS=1 requires *.fatbin files in prebuilt-fatbins context" >&2; exit 1; }; \
      cuda_flags+=(-Dfatbins=/mnt/fatbins); \
    else \
      cuda_flags+=(-Dnvcc=/usr/local/cuda/bin/nvcc -Dsm="${SM}"); \
    fi \
 && if [[ "${USE_PREBUILT_TP_FATBIN}" == 1 ]]; then \
      test -f /mnt/fatbins/tp_mailbox.fatbin || { echo "USE_PREBUILT_TP_FATBIN=1 requires tp_mailbox.fatbin in prebuilt-fatbins context" >&2; exit 1; }; \
      cuda_flags+=(-Dtp-fatbin=/mnt/fatbins/tp_mailbox.fatbin); \
    elif [[ "${TP_NVCC}" == 1 ]]; then \
      cuda_flags+=(-Dtp-nvcc=/usr/local/cuda/bin/nvcc); \
    fi \
 && start=${SECONDS} \
 && zig build ${steps} --prefix "${PREFIX}" --summary failures \
      ${ZIG_JOBS:+-j${ZIG_JOBS}} -Doptimize=fast -Dcpu="${ZIG_CPU}" -Dstrip="${STRIP}" \
      "${cuda_flags[@]}" -Dxgrammar=/src/xgrammar \
 && echo "zig build ${steps}: $((SECONDS - start)) s" \
 && rm -f "${PREFIX}"/bin/tf-qwen35-* \
 && test -x "${PREFIX}/native/bin/tensorfold-native"

COPY --from=codecs /codecs/lib/ ${PREFIX}/native/lib/
COPY --from=codecs /codecs/LICENSES/ ${PREFIX}/LICENSES/
# A kit's engine branch carries its notices under packaging/kits, as does an engine whose commits adapt a kit's patches
# without importing it. A lane with a kit must have them; any lane's are copied when the engine has them.
ARG KIT_REPO
RUN shopt -s nullglob \
 && mkdir -p "${PREFIX}/LICENSES/tensorfold" \
 && cp -r LICENSE NOTICE THIRD_PARTY_NOTICES.md LICENSES "${PREFIX}/LICENSES/tensorfold/" \
 && cp /src/xgrammar/LICENSE "${PREFIX}/LICENSES/xgrammar-Apache-2.0.txt" \
 && cp /src/xgrammar/NOTICE "${PREFIX}/LICENSES/xgrammar-NOTICE.txt" \
 && cp /src/xgrammar/3rdparty/dlpack/LICENSE "${PREFIX}/LICENSES/dlpack-Apache-2.0.txt" \
 && if [[ -n "${KIT_REPO}" || -d packaging/kits ]]; then cp -r packaging/kits "${PREFIX}/LICENSES/kits"; fi \
 && { echo "tf_repo=${TF_REPO}"; echo "tf_commit=$(git rev-parse HEAD)"; \
      echo "tf_version=$(sed -n 's/^[[:space:]]*\.version = "\([^"]*\)".*/\1/p' build.zig.zon)"; \
      echo "zig=${ZIG_VERSION} cpu=${ZIG_CPU} sm=${SM} optimize=fast strip=${STRIP}"; \
      echo "prebuilt_fatbins=${USE_PREBUILT_FATBINS} prebuilt_tp_fatbin=${USE_PREBUILT_TP_FATBIN} tp_nvcc=${TP_NVCC}"; \
      echo "arch=$(uname -m)"; \
      echo "nvcc=$(nvcc --version | grep -o 'V[0-9][0-9.]*' | head -1)"; echo "xgrammar=${XGRAMMAR_TAG} ${XGRAMMAR_COMMIT}"; \
    } > "${PREFIX}/BUILD-INFO" \
 && cat "${PREFIX}/BUILD-INFO"

# ---------------------------------------------------------------------------------------------------------------------
# NCCL: the CUDA runtime image carries libnccl.so.2, and the engine needs 2.30.0 or newer. When the base image's copy
# is older (or missing), NCCL_WHEEL=<version> installs that nvidia-nccl-cu13 wheel's library instead.
FROM toolchain AS nccl
ARG NCCL_WHEEL=
SHELL ["/bin/bash", "-o", "pipefail", "-c"]
RUN mkdir -p /opt/nccl \
 && if [[ -n "${NCCL_WHEEL}" ]]; then \
      apt-get update && apt-get install -y --no-install-recommends python3-pip python3-venv \
      && rm -rf /var/lib/apt/lists/* \
      && python3 -m venv /tmp/nv \
      && /tmp/nv/bin/pip install -q --no-cache-dir "nvidia-nccl-cu13==${NCCL_WHEEL}" \
      && cp -a "$(find /tmp/nv -name 'libnccl.so.2*' -type f | head -1)" /opt/nccl/libnccl.so.2 \
      && ls -l /opt/nccl; \
    fi

# ---------------------------------------------------------------------------------------------------------------------
# Runtime: the CUDA runtime image already carries everything the server dlopens besides the driver:
# libcublasLt.so.13 / libcublas.so.13 (cuBLAS 13.6) and libnccl.so.2. libcuda.so.1 and libnvidia-ml.so.1 come from the
# host driver through the NVIDIA container runtime (--gpus). The native engine uses no cuDNN.
# rdma-core adds libibverbs plus the mlx5 provider, which the engine's RoCE all-gather dlopens; without them (or
# without --device /dev/infiniband) every gather simply stays on NCCL.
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
ARG NCCL_MIN=2.30.0
# The lane and kit identity become labels below; an image without them would not say what it was built from. A lane
# without a kit passes all three kit arguments empty; a partial kit identity is refused.
RUN [[ -n "${RECIPE_LANE}" ]] || { echo "RECIPE_LANE is required" >&2; exit 1; } \
 && kit="${KIT_REPO:+1}${KIT_REV:+1}${KIT_SERIES_SHA256:+1}" \
 && [[ "${kit}" == "" || "${kit}" == 111 ]] \
      || { echo "KIT_REPO, KIT_REV and KIT_SERIES_SHA256 must all be set or all be empty" >&2; exit 1; } \
 && apt-get update \
 && apt-get install -y --no-install-recommends libibverbs1 ibverbs-providers rdma-core python3 \
 && rm -rf /var/lib/apt/lists/*
COPY --from=nccl /opt/nccl/ /opt/nccl/
COPY --from=build ${PREFIX}/ ${PREFIX}/
# A wheel's libnccl replaces the base image's; then the library the loader resolves must report the engine's minimum.
# ncclGetVersion needs no GPU; NCCL >= 2.9 encodes it as major*10000 + minor*100 + patch.
RUN shopt -s nullglob \
 && if [[ -f /opt/nccl/libnccl.so.2 ]]; then \
      existing=$(find /usr/lib /lib -name 'libnccl.so.2' | head -1) \
      && if [[ -n "${existing}" ]]; then dir=$(dirname "${existing}"); else dir=/usr/lib/$(uname -m)-linux-gnu; fi \
      && mkdir -p "${dir}" \
      && rm -f "${dir}"/libnccl.so.2 "${dir}"/libnccl.so.2.[0-9]*.[0-9]* \
      && cp -a /opt/nccl/libnccl.so.2 "${dir}/libnccl.so.2" \
      && echo "NCCL replaced from the wheel in ${dir}"; \
    fi \
 && rm -rf /opt/nccl \
 && ldconfig \
 && ver=$(python3 -c 'import ctypes; v = ctypes.c_int(); rc = ctypes.CDLL("libnccl.so.2").ncclGetVersion(ctypes.byref(v)); print(v.value if rc == 0 else -1)') \
 && min=$(awk -F. '{ print $1 * 10000 + $2 * 100 + $3 }' <<< "${NCCL_MIN}") \
 && echo "libnccl.so.2 as the loader resolves it: ncclGetVersion ${ver}, engine minimum ${NCCL_MIN} (${min})" \
 && { test "${ver}" -ge "${min}" \
      || { echo "libnccl is older than ${NCCL_MIN} or unreadable: pass --build-arg NCCL_WHEEL=<version>" >&2; exit 1; }; }
# `tensorfold` is the server too, as upstream's packaging links it (its docs run `tensorfold serve`); the CUDA dev CLI
# that a source install names bin/tensorfold is linked as `tensorfold-cuda`.
RUN shopt -s nullglob \
 && ln -s "${PREFIX}/native/bin/tensorfold-native" /usr/local/bin/tensorfold-native \
 && ln -s "${PREFIX}/native/bin/tensorfold-native" /usr/local/bin/tensorfold \
 && for exe in "${PREFIX}"/bin/*; do \
      name="${exe##*/}"; [[ "${name}" == tensorfold ]] && name=tensorfold-cuda; ln -s "${exe}" "/usr/local/bin/${name}"; \
    done \
 && test -x "${PREFIX}/native/bin/tensorfold-native"
# Shared container runtime contract: PID-1 entrypoint (rank 0/1 + Rank-1 SIGTERM flush), MemGuard, and health probe.
COPY runtime/ /opt/spark-inference/runtime/
ENV PYTHONPATH=/opt/spark-inference
RUN printf '#!/bin/sh\nexec python3 -m runtime.entrypoint "$@"\n' > /usr/local/bin/tensorfold-entrypoint \
 && printf '#!/bin/sh\nexec python3 -m runtime.health "$@"\n' > /usr/local/bin/tensorfold-health \
 && chmod 0755 /usr/local/bin/tensorfold-entrypoint /usr/local/bin/tensorfold-health \
 && /usr/local/bin/tensorfold-entrypoint --help > /dev/null \
 && /usr/local/bin/tensorfold-health --help > /dev/null
LABEL org.opencontainers.image.source="https://github.com/kelchm/spark-inference" \
      org.opencontainers.image.revision="${RECIPE_COMMIT}" \
      org.opencontainers.image.licenses="Apache-2.0" \
      org.opencontainers.image.description="TensorFold native engine for GLM-5.3-Flash on DGX Spark" \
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
