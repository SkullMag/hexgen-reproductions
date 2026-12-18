"""Bind an unattended STAR controller to one live allocation using a slice-local SSH key."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import shlex
import subprocess
import time

from stage import placements, base, save

REMOTE = "/home/ubuntu/star-campaign"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("reservation", "workspace"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--sid", required=True)
    args = parser.parse_args()
    root = args.workspace.resolve()
    stage = root / "stage-A"
    (a,) = placements(args.reservation, args.sid)
    if json.loads((stage / "placement.json").read_text()) != a:
        raise ValueError("Changed allocation")
    stamp = root / ("remote-setup-" + str(time.time_ns()))
    stamp.mkdir()

    def ssh(role, cmd, **kw):
        last = None
        for i in range(24):
            cp = base.ssh(stage, role, cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=125, **kw)
            if cp.returncode == 0:
                return cp.stdout
            last = cp.stderr.decode(errors="replace")
            if cp.returncode != 255:
                break
            time.sleep(5)
        raise RuntimeError(f"{role}: {last}")

    kdir = REMOTE + "/private"
    key = kdir + "/cluster"
    public = (
        ssh(
            "loadgen",
            f"umask 077; mkdir -p {kdir}; if [ ! -e {key} ]; then ssh-keygen -q -t ed25519 -N '' -f {key} -C star-local-{args.sid}; fi; cat {key}.pub",
        )
        .decode()
        .strip()
    )
    if (
        len(public.split()) != 3
        or public.split()[0] != "ssh-ed25519"
        or public.split()[2] != "star-local-" + args.sid
    ):
        raise ValueError("Unexpected guest key")
    roles = ("prefill-1", "decode-1", "decode-2", "loadgen")

    def prep(role):
        n = a["nodes"][role]
        pci = n["nic_pci"]
        addr = n["address"]
        script = f"""#!/bin/bash
set -eu
for attempt in {{1..60}}; do
 dev=$(ls /sys/bus/pci/devices/{pci}/net 2>/dev/null | head -n1)
 [ -n "$dev" ] && break
 sleep 1
done
test -n "$dev"
ip link set dev "$dev" up
ip addr replace {addr}/24 dev "$dev"
"""
        unit = """[Unit]
Description=HexGen experiment data interface
After=network-online.target
Wants=network-online.target
[Service]
Type=oneshot
ExecStart=/usr/local/sbin/star-data-up
RemainAfterExit=yes
[Install]
WantedBy=multi-user.target
"""
        import ipaddress

        gen = a["nodes"]["loadgen"]
        ipaddress.ip_address(gen["management_ip"])
        ipaddress.ip_address(gen["address"])
        auth = f'from="{gen["address"]},{gen["management_ip"]}",no-agent-forwarding,no-port-forwarding,no-X11-forwarding,no-pty {public}'
        cmd = f"""set -eu
umask 077
mkdir -p ~/.ssh
touch ~/.ssh/authorized_keys
grep -qxF -- {shlex.quote(auth)} ~/.ssh/authorized_keys || printf '%s\\n' {shlex.quote(auth)} >> ~/.ssh/authorized_keys
printf '%s' {shlex.quote(script)} | sudo tee /usr/local/sbin/star-data-up >/dev/null
sudo chmod 755 /usr/local/sbin/star-data-up
printf '%s' {shlex.quote(unit)} | sudo tee /etc/systemd/system/star-data.service >/dev/null
sudo systemctl daemon-reload
sudo systemctl enable --now star-data.service
hostname
ip route get {gen["address"]}
nproc
df -B1 /
"""
        out = ssh(role, cmd)
        (stamp / (role + ".txt")).write_bytes(out)

    with ThreadPoolExecutor(4) as pool:
        list(pool.map(prep, roles))
    # Prefer existing management devices. Using them separates controller traffic from the experiment LAN.
    gen = a["nodes"]["loadgen"]
    config = []
    for role in roles:
        n = a["nodes"][role]

        def test(addr):
            cmd = f"ssh -F /dev/null -i {key} -o IdentitiesOnly=yes -o BatchMode=yes -o ConnectTimeout=5 -o UserKnownHostsFile={kdir}/known_hosts -o StrictHostKeyChecking=accept-new ubuntu@{addr} hostname"
            return (
                ssh("loadgen", "if " + cmd + "; then echo reachable; else echo blocked; fi")
                .decode()
                .splitlines()[-1]
                == "reachable"
            )

        target = n["management_ip"] if test(n["management_ip"]) else n["address"]
        if target == n["address"] and not test(target):
            raise ValueError("Guest controller cannot SSH to " + role)
        config += [
            "Host " + n["management_ip"],
            "  HostName " + target,
            "  IdentitiesOnly yes",
            "  LogLevel ERROR",
            "",
        ]
    config += ["Host *", "  UserKnownHostsFile " + kdir + "/known_hosts", "  StrictHostKeyChecking yes", ""]
    cf = kdir + "/ssh_config"
    ssh("loadgen", f"umask 077; printf '%s' {shlex.quote(chr(10).join(config))} > {cf}")
    target = REMOTE + "/coordinator/reservation-01"
    ssh("loadgen", f"mkdir -p {target} {REMOTE}/engine {REMOTE}/inputs {REMOTE}/archive/campaign")
    for name in ("reservation.json", "plan.json", "placement.json"):
        data = (args.reservation / name).read_bytes()
        if name == "placement.json":
            j = json.loads(data)
            j.update(ssh_config=cf, ssh_key=key)
            data = (json.dumps(j, indent=2) + "\n").encode()
        ssh("loadgen", f"cat >{target}/{name}", input=data)
    save(stamp / "ready.json", dict(slice_id=args.sid, root=REMOTE, config=config, utc_ns=time.time_ns()))
    print(stamp / "ready.json", flush=True)


if __name__ == "__main__":
    main()
