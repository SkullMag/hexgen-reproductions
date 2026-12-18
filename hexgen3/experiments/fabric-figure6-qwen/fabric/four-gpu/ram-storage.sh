#!/usr/bin/env bash
# Dedicated small-disk campaign guest. Call after its final driver reboot.
set -euo pipefail
r=/mnt/hexgen-campaign-ram
[[ $(awk '/MemTotal:/ {print $2}' /proc/meminfo) -ge 110000000 ]]
sudo -n mkdir -p "$r"
if ! mountpoint -q "$r"; then
    sudo -n mount -t tmpfs -o size=88G,mode=0755 tmpfs "$r"
fi
[[ "$(findmnt -n -o FSTYPE --target "$r")" == tmpfs ]]
sudo -n chown "$(id -u):$(id -g)" "$r"
for name in hexgen2-qwen hexgen3-openr1 .cache; do
    # Only the small launcher payload or fresh package cache may predate this setup.
    mkdir -p "$HOME/$name" "$r/$name"
    if ! mountpoint -q "$HOME/$name"; then
        if [[ -n "$(ls -A "$r/$name")" ]]; then
            echo "Backing directory is unexpectedly populated for $name" >&2; exit 1
        fi
        cp -a "$HOME/$name/." "$r/$name/"
        sudo -n mount --bind "$r/$name" "$HOME/$name"
    fi
done
# cuda-toolchain packages need space in /usr/local and temporary download/build areas.
mkdir -p "$r/build-tmp"
for dest in /usr/local/cuda-12.6 /var/cache/apt/archives; do
    [[ ! -L "$dest" ]]
    sudo -n mkdir -p "$dest" "$r/root$dest"
    if ! mountpoint -q "$dest"; then
        sudo -n cp -a "$dest/." "$r/root$dest/"
        sudo -n mount --bind "$r/root$dest" "$dest"
    fi
done
df -h / "$r"; findmnt -r -n --target "$HOME/hexgen2-qwen"
