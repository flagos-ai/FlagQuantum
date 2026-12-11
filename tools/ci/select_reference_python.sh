#!/usr/bin/env bash
set -euo pipefail
shopt -s nullglob

# Prefer the administrator-provisioned cache to any per-runner downloads.
managed_cache=/opt/flagquantum-runners/tools/python-toolcache
for cache in "$managed_cache" "${RUNNER_TOOL_CACHE:-/opt/hostedtoolcache}"; do
  for python in "$cache"/Python/3.12.*/x64/bin/python3.12; do
    [[ -f "${python%/x64/bin/python3.12}/x64.complete" ]] || continue
    library="${python%/bin/python3.12}/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    if LD_LIBRARY_PATH="$library" "$python" -I -c 'import ensurepip, ssl, venv'; then
      printf 'LD_LIBRARY_PATH=%s\n' "$library" >> "$GITHUB_ENV"
      break 2
    fi
    unset python
  done
  unset python
done

if [[ -z "${python:-}" ]]; then
  python="$(command -v python3.12 || true)"
  if [[ -z "$python" ]] || ! "$python" -I -c 'import ensurepip, ssl, venv'; then
    echo "::error::A complete Python 3.12 toolchain is missing from this runner."
    exit 1
  fi
fi

printf 'executable=%s\n' "$python" >> "$GITHUB_OUTPUT"
printf 'Selected preinstalled Python 3.12: %s\n' "$python"
