ARG BASE_IMAGE=swr.cn-north-4.myhuaweicloud.com/ddn-k8s/docker.io/vllm/vllm-openai@sha256:50509e700235cea487715cedeb501d20a1cd15fa6a54ce93688284bd0d96995d
FROM ${BASE_IMAGE}

ARG FLAGTREE_VERSION=0.8.0+tileir3.6
ARG FLAGTREE_INDEX_URL=https://resource.flagos.net/repository/flagos-pypi-hosted/simple

# The TileIR wheel also supports native CUDA, but omits its standalone
# assembler and headers. Keep the pinned base image's CUDA tools only.
ENV TRITON_PTXAS_PATH=/opt/flagtree-cuda/ptxas \
    CPATH=/opt/flagtree-cuda/include

RUN nvidia="$(/usr/bin/python3 -c 'import pathlib, triton; print(pathlib.Path(triton.__file__).parent / "backends/nvidia")')" \
    && mkdir -p /opt/flagtree-cuda \
    && cp -L "$nvidia/bin/ptxas" "$TRITON_PTXAS_PATH" \
    && cp -RL "$nvidia/include" /opt/flagtree-cuda/ \
    && /usr/bin/python3 -m pip uninstall -y triton \
    && /usr/bin/python3 -m pip install --no-deps \
       "flagtree==${FLAGTREE_VERSION}" \
       --index-url "${FLAGTREE_INDEX_URL}" \
    && "$TRITON_PTXAS_PATH" --version \
    && test -r "$CPATH/cuda.h" \
    && /usr/bin/python3 -c \
       'from importlib import metadata; import sys; assert metadata.version("flagtree") == sys.argv[1]; assert metadata.packages_distributions().get("triton") == ["flagtree"]' \
       "${FLAGTREE_VERSION}"

ENV PYTHONDONTWRITEBYTECODE=1
ENTRYPOINT []
