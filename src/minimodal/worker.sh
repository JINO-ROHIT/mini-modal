#!/bin/sh

set -eu

if [ "$1" = check ]; then
    if command -v amd-smi >/dev/null; then
        amd-smi version
        amd-smi list
    elif command -v rocm-smi >/dev/null; then
        rocm-smi --showproductname --showdriverversion
    fi
    if [ -r /sys/module/amdgpu/version ]; then
        cat /sys/module/amdgpu/version
    fi
    exit
fi

image=$2
device=$3
entry=$4
function_name=$5

# Run as the current user, with access to both GPU device files.
container_user="$(id -u):$(id -g)"
kfd_group=$(stat -c %g /dev/kfd)
device_group=$(stat -c %g "$device")

# Unpack the project sent over SSH.
project=$(mktemp -d)
trap 'rm -rf -- "$project"' EXIT
tar -xzf - -C "$project"

docker run --rm \
    --device /dev/kfd --device "$device" \
    --user "$container_user" --group-add "$kfd_group" --group-add "$device_group" \
    --env HOME=/tmp --volume "$project:/project:ro" --workdir /project \
    --entrypoint python3 "$image" -u .minimodal/invoke.py "$entry" "$function_name"
