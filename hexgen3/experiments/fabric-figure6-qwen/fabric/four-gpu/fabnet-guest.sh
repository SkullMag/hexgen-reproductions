#!/usr/bin/env bash
# Invoked by the routed crosslink staging path, using broker-assigned addresses.
set -euo pipefail
bdf=$1
address=$2
prefix=$3
gateway=$4
shift 4
[[ $# == 2 ]]
ports=(/sys/bus/pci/devices/"$bdf"/net/*)
[[ ${#ports[@]} == 1 && -e ${ports[0]} ]]
nic=${ports[0]##*/}
defaults_before=$( { ip -4 route show default; ip -6 route show default; } )
if [[ " $defaults_before " == *" dev $nic "* ]]; then
    echo "Refusing to bind the interface carrying a default route" >&2
    exit 1
fi
sudo -n ip link set dev "$nic" up
sudo -n ip address replace "$address/$prefix" dev "$nic"
for remote in "$@"; do
    sudo -n ip route replace "$remote" via "$gateway" dev "$nic" src "$address"
done
defaults_after=$( { ip -4 route show default; ip -6 route show default; } )
[[ "$defaults_after" == "$defaults_before" ]]
ip -j addr show dev "$nic"
ip -j route show dev "$nic"
