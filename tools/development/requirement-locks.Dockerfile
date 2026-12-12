# Copyright 2023 Google LLC
# SPDX-License-Identifier: Apache-2.0
# Adapted from Qualtran v0.7.0 dev_tools/requirements/Dockerfile.
FROM python:3.10

WORKDIR /pip-compile
COPY envs/pip-tools.env.txt ./
RUN python -m pip install -r pip-tools.env.txt
COPY deps/ ./deps/
COPY envs/ ./envs/
COPY tools/ ./tools/
RUN python -m tools.development.requirement_locks --source-root /pip-compile --output /pip-compile/envs
