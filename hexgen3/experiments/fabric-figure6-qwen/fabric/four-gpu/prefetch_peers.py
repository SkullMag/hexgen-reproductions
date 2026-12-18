"""Fetch one verified copy of each shard over the WAN across designated GPU hosts, then distribute over the slice."""

from concurrent.futures import ThreadPoolExecutor
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import subprocess
import threading
import time
from urllib.error import URLError
from urllib.request import ProxyHandler, build_opener

PORT = 18328


def distribute(root, shards, fetcher, config):
    role = config["role"]
    addresses = config["addresses"]
    if config.get("fleet") == "C":
        roles = ["prefill-1", "prefill-2", "decode-1", "decode-2"]
        owners = roles[:2]
        prefix = "Clength"
    elif config.get("fleet")=="STAR":
        roles=["prefill-1","decode-1","decode-2"]
        owners=roles
        prefix="Star"
    else:
        roles = ["prefill", "decode-1", "decode-2"]
        owners = roles
        prefix = "Dlong"
    if set(addresses) != set(roles) or role not in roles:
        raise ValueError("Checkpoint peers differ from the assigned GPU roles")
    stage = Path(prefix + "-prefetch-" + config["attempt"])
    pub = stage / "published"
    pub.mkdir(parents=True)
    opener = build_opener(ProxyHandler({}))
    done = {role}
    server = ThreadingHTTPServer(
        (addresses[role], PORT), partial(SimpleHTTPRequestHandler, directory=str(pub))
    )
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    def url(peer, name):
        return f"http://{addresses[peer]}:{PORT}/{name}"

    def exists(peer, name):
        from urllib.request import Request

        try:
            with opener.open(
                Request(url(peer, name), method="HEAD"), timeout=3
            ) as response:
                return response.status == 200
        except (URLError, OSError):
            return False

    def verified(p, n):
        return (
            p.is_file()
            and p.stat().st_size == shards[n]["size"]
            and fetcher.sha256(p) == shards[n]["sha256"]
        )

    def obtain(item):
        idx, name = item
        source = owners[idx % len(owners)]
        target = root / name
        if not verified(target, name):
            if source == role:
                fetcher.fetch_wan(name, shards[name], target)
            else:
                deadline = time.monotonic() + 2400
                while not exists(source, name):
                    if any(exists(r, "failure.json") for r in roles if r != role):
                        raise RuntimeError("Peer reported checkpoint failure")
                    if time.monotonic() >= deadline:
                        raise TimeoutError(
                            f"Peer checkpoint deadline {role} <- {source}: {name}"
                        )
                    time.sleep(3)
                tmp = root / (name + "." + stage.name + ".incoming")
                t = time.monotonic_ns()
                cp = subprocess.run(
                    [
                        "curl",
                        "--noproxy",
                        "*",
                        "-fsS",
                        "--retry",
                        "3",
                        "--max-time",
                        "240",
                        "--output",
                        str(tmp),
                        "--write-out",
                        "%{size_download} %{time_total} %{speed_download}",
                        url(source, name),
                    ],
                    text=True,
                    capture_output=True,
                    check=True,
                )
                if not verified(tmp, name):
                    raise ValueError("Private LAN returned mismatched shard: " + name)
                os.link(tmp, target)
                tmp.unlink()
                print(
                    json.dumps(
                        {
                            "event": "verified_private_copy",
                            "source": source,
                            "target": role,
                            "file": name,
                            "transfer_ns": time.monotonic_ns() - t,
                            "size_time_speed_Bps": cp.stdout,
                            "sha256": shards[name]["sha256"],
                        }
                    ),
                    flush=True,
                )
        if not verified(target, name):
            raise ValueError("Unexpected completed shard: " + name)
        if source == role:
            (pub / name).symlink_to(target.resolve())
        print("verified", name, flush=True)

    indexed = list(enumerate(sorted(shards)))
    try:
        # WAN owners start first. Delaying peer reads until this guest's own files are public avoids circular waits.
        for group, workers in (
            ([e for e in indexed if owners[e[0] % len(owners)] == role], 2),
            ([e for e in indexed if owners[e[0] % len(owners)] != role], 2),
        ):
            with ThreadPoolExecutor(workers) as pool:
                list(pool.map(obtain, group))
        (pub / "complete.json").write_text(
            json.dumps({"utc_ns": time.time_ns(), "verified_shards": len(indexed)})
        )
        deadline = time.monotonic() + 2400
        while len(done) < len(roles):
            for peer in set(roles) - done:
                if exists(peer, "complete.json"):
                    done.add(peer)
                elif exists(peer, "failure.json"):
                    raise RuntimeError("Peer reported checkpoint failure")
            if time.monotonic() > deadline:
                raise TimeoutError("Waiting for peer checkpoint finish")
            time.sleep(2)
        time.sleep(10)
    except BaseException as exc:
        (pub / "failure.json").write_text(
            json.dumps({"utc_ns": time.time_ns(), "error": str(exc)})
        )
        time.sleep(12)
        raise
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
