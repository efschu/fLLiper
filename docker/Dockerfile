# syntax=docker/dockerfile:1
# SPDX-License-Identifier: Apache-2.0
#
# The image of fLLiper, one for all models. In a clone of the repository:
#
#   docker build -f docker/Dockerfile --build-arg REVISION=$(git rev-parse HEAD) -t flliper:0.1 .
#
# In it: Ubuntu, NVIDIA's compilers and libraries the way NVIDIA packs them, two Python environments, and this repository with its own libraries compiled. There are two environments because no version
# of CUDA knows all the cards: 13.0 is for the RTX cards, 12.8 the last one for a Tesla V100.
# Not in it, the host has them: both drivers, the module for direct copies between the cards, the weights.
# The kernels that depend on the model are compiled by its first start. docker/add_kernels.sh puts them into the image afterwards.

# The one place to change the base. Ubuntu 24.04, or anything built on it: NVIDIA's own container would be nvidia/cuda:13.0.2-devel-ubuntu24.04
ARG BASE=ubuntu:24.04@sha256:541f4bc68ba6724c7bbf055e3f8e9fd1be134f690a5521a22e7904249ed82f09


# ---- what comes as a file ----------------------------------------------------------------------------------------------------------------------------------------------------------------------
FROM ${BASE} AS files
# Four files belong to the release, nobody else keeps them in this form. To build without it: the four in a folder, `python3 -m http.server` there, and --build-arg FILES=http://<address>:8000
ARG FILES=https://github.com/efschu/fLLiper/releases/download/v0.1
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates git unzip xz-utils
# FlashInfer, built from its source at https://github.com/flashinfer-ai/flashinfer/commit/2f3bc5ac, unchanged. That is later than the release 0.7.0, whose number it still carries (Apache-2.0)
ADD --checksum=sha256:708abc835862ecc0b35ccecda84f608851026680542d8e2eb9dfeabfd1ee5e1b ${FILES}/flashinfer_python-0.7.0-py3-none-any.whl /both/flashinfer_python-0.7.0-py3-none-any.whl
# sgl-kernel/ of this repository, compiled for the RTX 30 and 50 series (Apache-2.0). The folder it was compiled in, which its messages name, was changed afterwards to one of the same length
ADD --checksum=sha256:59dec42a50237bff1af3f6bcd84c4d77d9cff8debc553d12cc02bb73871e8282 ${FILES}/sglang_kernel-0.4.4-cp310-abi3-linux_x86_64.whl /rtx/sglang_kernel-0.4.4-cp310-abi3-linux_x86_64.whl
# vLLM with kernels for the V100, by 1CatAI (Apache-2.0). Stay with this version: the licence of later ones is another one
ADD --checksum=sha256:a27afc512cf29d4baa322366f92b32f1d0ddec6d7178b0bf4351ad00c1958baa ${FILES}/1cat_vllm-1.5.2%2Bcu128-cp312-cp312-linux_x86_64.whl /v100/1cat_vllm-1.5.2+cu128-cp312-cp312-linux_x86_64.whl
# The kernels of ExLlamaV3, by the project itself (MIT)
ADD --checksum=sha256:6c206825fdfb6c48b15ed410e700766309feb5d9d59336bc432be3cfef9b2c52 https://github.com/turboderp-org/exllamav3/releases/download/v1.7.5/exllamav3-1.7.5%2Bcu132.torch2.11.0-cp312-cp312-linux_x86_64.whl /exllamav3.whl
# FFmpeg without the parts under the GPL (LGPL-3.0), for torchcodec, which reads videos with it: github.com/FFmpeg-Builds/FFmpeg-Builds, autobuild-2026-11-30-12-45. Its source lies beside it
ADD --checksum=sha256:179ac9ed630bb93420b17fd21a4c790cf32e10e6a171ea40decff096d103f727 ${FILES}/ffmpeg-n8.1.3-1018-g945159fc5b-linux64-lgpl-shared-8.1.tar.xz /ffmpeg.tar.xz
RUN mkdir -p /out/exl3-ext /out/ffmpeg \
 && unzip -j /exllamav3.whl 'exllamav3_ext*.so' '*.dist-info/licenses/LICENSE' -d /out/exl3-ext \
 && tar xJf /ffmpeg.tar.xz -C /out/ffmpeg --strip-components=1 --wildcards '*/lib/*.so*' '*/LICENSE.txt'
# What is committed, without the history
COPY .git /git
ARG REVISION
RUN git clone -q --depth 1 file:///git /out/src && git -C /out/src remote remove origin \
 && { [ "$(git -C /out/src rev-parse HEAD)" = "$REVISION" ] || { echo "REVISION=$REVISION is not what is checked out: --build-arg REVISION=\$(git rev-parse HEAD)"; exit 1; }; }


# ---- the image ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
FROM ${BASE}
ENV DEBIAN_FRONTEND=noninteractive LANG=C.UTF-8

# Compilers and headers of both versions of CUDA, 0.7 GB. The libraries of CUDA come with torch, as Python packages. A start still compiles, for the card it finds
ADD --chmod=644 --checksum=sha256:25100d6f2eccaee7d6719a70e3c0c6145064aa9edc2c32148f693ac4c524a376 https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64/cuda-archive-keyring.gpg /usr/share/keyrings/cuda.gpg
RUN set -eu; apt-get update; apt-get install -y --no-install-recommends ca-certificates; \
    echo "deb [signed-by=/usr/share/keyrings/cuda.gpg] https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64/ /" > /etc/apt/sources.list.d/cuda.list; \
    apt-get update; apt-get install -y --no-install-recommends \
      python3.12 python3.12-dev build-essential git curl jq libssl-dev procps psmisc iproute2 util-linux mount \
      cuda-nvcc-13-0=13.0.88-1 cuda-cudart-dev-13-0=13.0.96-1 cuda-nvcc-12-8=12.8.93-1 cuda-cudart-dev-12-8=12.8.90-1; \
    ln -sfn cuda-13.0 /usr/local/cuda; rm -rf /var/lib/apt/lists/*

# The two environments in one step: uv puts a package that both of them have on the disk once. The compilers find the headers of CUDA's libraries (cuBLAS, cuRAND, ...) through links
COPY --from=ghcr.io/astral-sh/uv:0.12.6@sha256:88bc6eb1ccd4b82efd0e1b530caffabddf50dc2bf612e66c14ea25b8ee8a4d3d /uv /usr/local/bin/uv
COPY docker/requirements.txt docker/requirements-rtx.txt docker/requirements-v100.txt python/flliper/multimodal_gen/requirements-bild.txt /opt/flliper/packages/
RUN --mount=type=bind,from=files,source=/,target=/files \
    set -eu; cd /opt/flliper; export UV_CACHE_DIR=/opt/uv-cache UV_LINK_MODE=hardlink UV_COMPILE_BYTECODE=1 UV_PYTHON_DOWNLOADS=never UV_NO_PROGRESS=1; \
    uv venv -q -p /usr/bin/python3.12 /opt/venv; uv venv -q -p /usr/bin/python3.12 v100; \
    uv pip install -p /opt/venv --no-deps -r packages/requirements.txt -r packages/requirements-rtx.txt /files/both/*.whl /files/rtx/*.whl; \
    uv pip install -p ./v100 --no-deps -r packages/requirements.txt -r packages/requirements-v100.txt /files/both/*.whl /files/v100/*.whl; \
    uv pip install -p /opt/venv --no-deps --target pictures -r packages/requirements-bild.txt; \
    rm -rf /opt/uv-cache; \
    headers() { to=$1/include; shift; for f; do [ -e "$to/${f##*/}" ] || ln -s "$f" "$to"; done; }; \
    headers /usr/local/cuda-13.0 /opt/venv/lib/python3.12/site-packages/nvidia/cu13/include/*.h; \
    headers /usr/local/cuda-12.8 /opt/flliper/v100/lib/python3.12/site-packages/nvidia/*/include/*.h; \
    echo /opt/flliper/src/python > /opt/venv/lib/python3.12/site-packages/flliper.pth

# Where things are. The folders below /root/.cache are the ones the start commands put a volume on; Docker fills a new volume with what the image has there
ENV PATH=/opt/venv/bin:/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin \
    VIRTUAL_ENV=/opt/venv \
    CUDA_HOME=/usr/local/cuda \
    LIBRARY_PATH=/usr/local/cuda/lib64/stubs \
    LD_LIBRARY_PATH=/opt/venv/lib/python3.12/site-packages/nvidia/cu13/lib:/opt/flliper/ffmpeg/lib:/usr/local/cuda/lib64 \
    NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility \
    FLASHINFER_NO_DOWNLOAD=1 \
    TRITON_CACHE_DIR=/root/.triton \
    FLLIPER_FORMHP_GRAPH_LIB_DIR=/root/.cache/flliper-formhp-graph-lib \
    FLLIPER_FORMHP_CPU_LIB_DIR=/root/.cache/flliper-formhp-graph-lib/cpu \
    FLLIPER_FORMHP_DOOR_LIB_DIR=/root/.cache/flliper-formhp-graph-lib/door \
    FLLIPER_FORMHP_ZC_LIB_DIR=/root/.cache/flliper-formhp-graph-lib/zc \
    FLLIPER_BARLINK_BAR1_NV_SOURCE=/opt/nvidia-open-595 \
    FLLIPER_BARLINK_LAUNCH_DUMP=0 \
    HICACHE_STORAGE_DIR=/var/lib/flliper/hicache-l3 \
    FLLIPER_PDFLIP_EVIDENCE_DIR=/var/lib/flliper/evidence \
    FLLIPER_PDFLIP_GPU_ARB=/var/lib/flliper/arb \
    FLLIPER_PDFLIP_STORE_ROOT=/var/lib/flliper/hicache

COPY --from=files /out/exl3-ext /opt/flliper/exl3-ext
COPY --from=files /out/ffmpeg /opt/flliper/ffmpeg
COPY --from=files /out/src /opt/flliper/src

# The server's own libraries, for the RTX cards and for the V100, and torch_memory_saver with this project's patch for each of the two
ARG VERSION=0.1.0
RUN set -eu; cd /opt/flliper; mkdir -p /root/.triton v100/tms; \
    printf '__version__ = "%s"\n__version_tuple__ = tuple(__version__.split("."))\n' "$VERSION" > src/python/flliper/_version.py; \
    python -m compileall -q -j 0 src/python/flliper; \
    python -m flliper.srt.prebuild; env -u LD_LIBRARY_PATH PYTHONPATH=src/python v100/bin/python -m flliper.srt.prebuild --v100; \
    saver() { so=$(bash src/scripts/pdflip/tms/build_tms_preload.sh --cuda ${1} --venv ${2} --out-dir ${3}); ln -s "${so##*/}" "${3}/torch_memory_saver_hook_mode_preload_cu${1}_ring_current.so"; }; \
    saver 13 /opt/venv $PWD/tms; saver 12 $PWD/v100 $PWD/v100/tms; \
    cp -r /opt/venv/lib/python3.12/site-packages/torch_memory_saver v100/tms/; \
    [ -z "$(git -C src status --porcelain)" ] || { echo "compiling has changed the sources:"; git -C src status --porcelain; exit 1; }

# Qwen3.8-27B, whose cards take turns at reading and at writing (MODE=pdflip): its entry, its profiles and the places where that one looks. The other models are started with scripts/serve.
# Of the profiles in docker/flliper/profiles_release it takes the three that the guide names, and what they read. The others stay in the repository
# `selfcheck` compares the checksum of the kernels' wheel with the one that pip leaves beside an installed file. uv leaves none, so the one that ADD has compared is written there
ARG REVISION
RUN set -eu; cd /opt/flliper; d=src/docker; wheel=59dec42a50237bff1af3f6bcd84c4d77d9cff8debc553d12cc02bb73871e8282; mkdir -p profiles/27b devtools /etc/flliper; \
    install -m 755 -t . $d/pdflip-release/entrypoint.sh $d/flliper/healthcheck.sh; install -m 755 -t devtools src/scripts/pdflip/devtools/*.sh; \
    install -m 755 $d/flliper-entrypoint.sh /usr/local/bin/; cp $d/flliper-chat_template.jinja /etc/flliper/chat_template.jinja; \
    (cd $d/flliper/profiles_release; cp 27b.env 27b-nvfp4.env 27b-fp8.env 27b-base.env 27b-nvfp4.pchunk.json /opt/flliper/profiles/); \
    cp $d/flliper/profile_data/xchg_census_weg2xsn246_27198a2711.json $d/flliper/profile_data/card_library.json profiles/27b/; \
    printf '{"release": "%s", "revision": "%s", "kernel_wheel_sha256": "%s"}\n' "$VERSION" "$REVISION" $wheel > BUILD_INFO.json; \
    printf '{"url": "file:///files/rtx/sglang_kernel-0.4.4-cp310-abi3-linux_x86_64.whl", "archive_info": {"hash": "sha256=%s"}}\n' $wheel > /opt/venv/lib/python3.12/site-packages/sglang_kernel-0.4.4.dist-info/direct_url.json; \
    for line in 27b nf; do ln -s src src-$line; ln -s tms tms-$line; ln -s BUILD_INFO.json BUILD_INFO-$line.json; ln -s py312_cu130 /root/.cache/torch_extensions/py312_cu130-$line; done
ENV FLLIPER_VERSION=${VERSION} FLLIPER_REVISION=${REVISION} FLLIPER_REVISION_27B=${REVISION} FLLIPER_REVISION_NF=${REVISION}

LABEL org.opencontainers.image.title="fLLiper" \
      org.opencontainers.image.version="${VERSION}" \
      org.opencontainers.image.revision="${REVISION}" \
      org.opencontainers.image.source="https://github.com/efschu/fLLiper"
EXPOSE 30000 30030
STOPSIGNAL SIGTERM
HEALTHCHECK --interval=30s --timeout=10s --start-period=7200s --retries=3 CMD ["/opt/flliper/healthcheck.sh"]
ENTRYPOINT ["/opt/flliper/entrypoint.sh"]
