#!/usr/bin/env bash
# Start a Jupyter server reachable only through the NetBird network.
#
# The server listens on this machine's NetBird IP (never on 0.0.0.0) and keeps
# Jupyter's token authentication, so only NetBird peers holding the token can
# run code here. NetBird already encrypts the traffic (WireGuard).
#
# Usage: scripts/start-jupyter-netbird.sh [--port PORT] [--extra cuda|cpu]
#   --port   port to listen on (default: 8888)
#   --extra  PyTorch build to install and use (default: cuda)
#
# Then, from another NetBird peer, connect a notebook to the URL printed below
# (VS Code: "Select Kernel" > "Existing Jupyter Server").

set -euo pipefail

port=8888
extra=cuda

while [[ $# -gt 0 ]]; do
    case "$1" in
        --port)
            port="$2"
            shift 2
            ;;
        --extra)
            extra="$2"
            shift 2
            ;;
        -h | --help)
            sed -n '2,13p' "$0" | sed 's/^# \{0,1\}//'
            exit 0
            ;;
        *)
            echo "Unknown option: $1 (see --help)" >&2
            exit 2
            ;;
    esac
done

if [[ "$extra" != "cuda" && "$extra" != "cpu" ]]; then
    echo "--extra must be 'cuda' or 'cpu', got '$extra'" >&2
    exit 2
fi

for command in netbird uv; do
    if ! command -v "$command" > /dev/null; then
        echo "'$command' is not installed or not in PATH" >&2
        exit 1
    fi
done

# Run from the repository root: the notebooks look for `utilities/` from the kernel's working directory.
repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"

netbird_status="$(netbird status)"
netbird_ip="$(awk '/^NetBird IP:/ { split($3, address, "/"); print address[1] }' <<< "$netbird_status")"
netbird_fqdn="$(awk '/^FQDN:/ { print $2 }' <<< "$netbird_status")"

if [[ -z "$netbird_ip" ]]; then
    echo "No NetBird IP found: is NetBird connected? (netbird up)" >&2
    exit 1
fi

echo "Installing dependencies with the '$extra' extra..."
uv sync --extra "$extra"

echo
echo "PyTorch on this machine:"
uv run --extra "$extra" python -c '
import torch
if torch.cuda.is_available():
    name = torch.cuda.get_device_name(0)
    major, minor = torch.cuda.get_device_capability(0)
    architecture = f"sm_{major}{minor}"
    print(f"  {torch.__version__}, CUDA available: {name} ({architecture})")
    if architecture not in torch.cuda.get_arch_list():
        print(f"  WARNING: this PyTorch build has no kernels for {architecture}; GPU training may fail.")
else:
    print(f"  {torch.__version__}, CPU only (no NVIDIA driver or GPU visible)")
'

echo
echo "Jupyter server on http://${netbird_fqdn:-$netbird_ip}:$port (NetBird only)."
echo "Copy the NetBird URL printed by Jupyter below (it ends with the access token);"
echo "you can replace its IP by the name above. Never share the token outside NetBird."
echo "Stop with Ctrl+C."
echo

exec uv run --extra "$extra" jupyter server \
    --no-browser \
    --ip="$netbird_ip" \
    --port="$port" \
    --ServerApp.port_retries=0 \
    --ServerApp.root_dir="$repo_root"
