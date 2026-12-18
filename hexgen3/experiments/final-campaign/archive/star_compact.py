"""Preserve/rebuild the exact sealed STAR zstd handoff using independently held source ranges."""
import argparse
import collections
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

from star_pack import digest, put, require, safe_name

DIRECTORY = "campaign/compact-handoff-v1"
POINTER = "qualification/final-guest-handoff.json"
RAW = "qualification/guest-and-qualification.tar.zst"
INDEX = "campaign/compact-source-index-v1.json"
PAYLOADS = ("recipe.json.zst", "literals.zst")
BLOCK = 1024 * 1024


def read(path):
    return json.loads(path.read_bytes())


def sha(data):
    return hashlib.sha256(data).hexdigest()


def anchors(blob):
    """Sample positions from content so a change in the outer byte offset does not hide a match."""
    end = len(blob) - 20
    i = -1
    while (i := blob.find(b"\xf7", i + 1)) >= 0:
        if i < end and blob[i + 1] & 15 == 10:
            yield i


def common_bytes(target, source, limit, target_start, source_start, reverse=False):
    lo, hi = 0, limit
    while lo < hi:
        n = (lo + hi + 1) // 2
        if reverse:
            matches = target[target_start - n:target_start] == source[source_start - n:source_start]
        else:
            matches = target[target_start:target_start + n] == source[source_start:source_start + n]
        if matches:
            lo = n
        else:
            hi = n - 1
    return lo


def split(target, sources, locators):
    by_anchor = {}
    for key, blob in sources.items():
        for pos in anchors(blob):
            by_anchor.setdefault(blob[pos:pos + 20], (key, pos))
    last, references, literals = 0, [], bytearray()
    for pos in anchors(target):
        if pos < last:
            continue
        match = by_anchor.get(target[pos:pos + 20])
        if not match:
            continue
        key, offset = match
        blob = sources[key]
        before = common_bytes(target, blob, min(pos - last, offset), pos, offset, True)
        after = common_bytes(target, blob, min(len(target) - pos - 20, len(blob) - offset - 20), pos + 20, offset + 20)
        start, n = pos - before, before + 20 + after
        if n < 256:
            continue
        literals.extend(target[last:start])
        references.append([start, n, key, offset - before])
        last = start + n
    literals.extend(target[last:])
    recipe = {"schema_version": 1, "archive_bytes": len(target), "archive_sha256": sha(target),
              "literal_bytes": len(literals), "literal_sha256": sha(literals), "references": references,
              "sources": {key: locators[key] for key in sorted({r[2] for r in references})}}
    return recipe, literals


def guest_sources(engine, index):
    sources, locators = {}, {}
    by_size = index["members_by_size"]
    for stage in (engine / "stage-A", engine / "stage-B"):
        for path in stage.rglob("*"):
            if (path.is_symlink() or not path.is_file() or path.name in {"known_hosts", "authorized_keys", "ssh_config", "token.json"}
                or set(path.parts) & {"__pycache__", "private", ".git"}):
                continue
            candidates = by_size.get(str(path.stat().st_size))
            if candidates:
                data = path.read_bytes()
                key = sha(data)
                if key in candidates:
                    sources[key] = data
                    locators[key] = candidates[key]
    return sources, locators


def prepare(root, engine, index_path):
    pointer, pack = root / POINTER, root / RAW
    h = read(pointer)
    require(h['status'] == 'guest_evidence_complete' and h['archive'] == pack.name, "Missing sealed final handoff")
    require(pack.stat().st_size == h["archive_bytes"] and digest(pack) == h["archive_sha256"], "Final source differs")
    dest = root / DIRECTORY
    if dest.is_dir():
        existing = read(dest / "ready.json")
        require(existing['pointer_sha256'] == digest(pointer) and existing['source_index_sha256'] == digest(index_path), "Previous compact binding differs")
        for name,info in existing["files"].items():
            require(digest(dest / name) == info["sha256"], "Previously published compact guest file changed")
        return existing
    sources, locators = guest_sources(engine, read(index_path))
    recipe, literals = split(pack.read_bytes(), sources, locators)
    require(recipe["archive_sha256"] == h["archive_sha256"], "Final pack changed during preparation")
    dest.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(prefix=".compact-build-", dir=dest.parent) as tmp:
        out = Path(tmp) / "bundle"
        out.mkdir()
        for name, payload in zip(PAYLOADS, (json.dumps(recipe, sort_keys=True, separators=(",", ":")).encode(), literals)):
            with (out / name).open("xb") as f:
                subprocess.run(["zstd", "-q", "-3", "-c"], input=payload, stdout=f, check=True)
        ready = {"schema_version": 1, "scope": "exact_compressed_handoff", "slice_id": h["slice_id"],
                 "archive_bytes": h["archive_bytes"], "archive_sha256": h["archive_sha256"],
                 "pointer_sha256": digest(pointer), "source_index_sha256": digest(index_path),
                 "referenced_bytes": sum(r[1] for r in recipe["references"]),
                 "files": {n: {"bytes": (out / n).stat().st_size, "sha256": digest(out / n)} for n in PAYLOADS}}
        put(out / "ready.json", ready)
        os.rename(out, dest)
    return ready


def resolve_index(root, expected):
    require(isinstance(expected,str) and len(expected)==64 and all(c in "0123456789abcdef" for c in expected),
            "Invalid source-index SHA-256")
    enrolled = root / "campaign/compact-source-indices" / (expected + ".json")
    for path in (root / INDEX, enrolled):
        if path.is_file() and digest(path) == expected:
            return path
    raise ValueError("Guest compact source index has no authenticated off-slice copy")


def enroll_sources(root):
    """Freeze signed currently retained sources under their content digest, without replacing older snapshots."""
    from star_pack import atomic_bytes, stream_members
    archives, members = {}, {}
    patterns = ("qualification/*/capsule-receipt.json","summaries/*/receipt.json","partial-attempts/*/receipt.json")
    for pattern in patterns:
        for path in sorted(root.glob(pattern)):
            receipt = read(path)
            name = safe_name(receipt["archive"])
            blob = root / name
            require(digest(blob) == receipt["archive_sha256"], "Raw pack changed since verification")
            hashes, _, sizes = stream_members(blob)
            if pattern.startswith("qualification"):
                require(hashes == read(path.parent / "member-hashes.json"), "Qualification source manifest differs")
            archives[name] = {"archive_sha256":receipt["archive_sha256"],"receipt":str(path.relative_to(root))}
            for member, key in hashes.items():
                size = sizes[member]
                if size >= 65536:
                    members.setdefault(str(size),{}).setdefault(key,[name,member])
    data = json.dumps({"schema_version":1,"source_archives":archives,"members_by_size":members},
                      separators=(",",":"),sort_keys=True).encode() + b"\n"
    filename = root / "campaign/compact-source-indices" / (sha(data)+".json")
    if not filename.exists():
        atomic_bytes(filename,data)
    require(digest(filename) == sha(data),"Named source-index snapshot differs")
    return {"source_index":str(filename.relative_to(root)),"source_index_sha256":sha(data),"archives":len(archives)}


def check_ready(root, ready):
    pointer = read(root / POINTER)
    require(pointer['status'] == 'guest_evidence_complete' and pointer['archive'] == Path(RAW).name and
            ready["schema_version"] == 1 and ready["scope"] == "exact_compressed_handoff" and
            set(ready['files']) == set(PAYLOADS) and ready['pointer_sha256'] == digest(root / POINTER) and
            resolve_index(root, ready['source_index_sha256']).is_file() and
            all(ready[k] == pointer[k] for k in ("slice_id", "archive_sha256", "archive_bytes")),
            "Compact handoff pointer, original compressed identity, or local source index differs")
    for info in ready["files"].values():
        require(type(info['bytes']) is int and info['bytes'] > 0 and len(info['sha256']) == 64,
                "Invalid compact component size or digest")
    return pointer


def local_sources(root, recipe, index):
    work = collections.defaultdict(dict)
    for key, (pack, member) in recipe["sources"].items():
        require(pack in index["source_archives"] and safe_name(pack) == pack and safe_name(member) == member,
                "Unknown compact source archive or member")
        work[pack][member] = key
    sources = {}
    for name, need in work.items():
        declared = index["source_archives"][name]
        receipt = read(root / safe_name(declared['receipt']))
        pack = root / name
        require(receipt["archive"] == name and receipt["archive_sha256"] == declared["archive_sha256"] == digest(pack),
                "Retained source archive no longer matches both receipts")
        with subprocess.Popen(["zstd", "-qdc", str(pack)], stdout=subprocess.PIPE) as z:
            try:
                with tarfile.open(fileobj=z.stdout, mode="r|") as tar:
                    for f in tar:
                        if f.name not in need:
                            continue
                        key = need[f.name]
                        require(f.isfile() and key not in sources and
                                index["members_by_size"].get(str(f.size), {}).get(key) == [name, f.name],
                                "Compact member missing from the verified basename, size and SHA index")
                        b = tar.extractfile(f).read()
                        require(sha(b) == key, "Referenced source member checksum differs")
                        sources[key] = b
                while z.stdout.read(BLOCK):
                    pass
            except BaseException:
                z.kill()
                raise
            require(z.wait() == 0, "Retained source pack failed zstd readback")
    require(set(sources) == set(recipe["sources"]), "Missing indexed source members")
    return sources


def emit(root, out):
    base = root / DIRECTORY
    ready = read(base / "ready.json")
    h = check_ready(root, ready)
    for name, info in ready["files"].items():
        p = base / name
        require(p.stat().st_size == info["bytes"] and digest(p) == info["sha256"], "Compact component checksum differs")
    recipe = json.loads(subprocess.check_output(["zstd", "-qdc", str(base / PAYLOADS[0])]))
    require(recipe["schema_version"] == 1 and all(recipe[k] == h[k] for k in ("archive_bytes", "archive_sha256")), "Compact recipe identity differs")
    src = local_sources(root, recipe, read(resolve_index(root,ready["source_index_sha256"])))
    orig, lit = hashlib.sha256(), hashlib.sha256()
    cursor = 0
    lit_count = 0

    def write(data):
        orig.update(data)
        out.write(data)

    with subprocess.Popen(["zstd", "-qdc", str(base / PAYLOADS[1])], stdout=subprocess.PIPE) as z:
        def copy_literals(n):
            nonlocal lit_count
            while n:
                data = z.stdout.read(min(n, BLOCK))
                require(data, "Truncated compact literal stream")
                write(data)
                lit.update(data)
                lit_count += len(data)
                n -= len(data)
        try:
            for at, length, key, off in recipe["references"]:
                require(all(type(x) is int for x in (at,length,off)) and cursor <= at < h["archive_bytes"] and
                        length > 0 and at + length <= h["archive_bytes"] and key in src and
                        0 <= off <= len(src[key])-length, "Invalid compact reconstruction range")
                copy_literals(at - cursor)
                write(memoryview(src[key])[off:off+length])
                cursor = at + length
            copy_literals(h["archive_bytes"] - cursor)
            require(not z.stdout.read(1) and z.wait() == 0, "Unexpected remaining or damaged compact literals")
        except BaseException:
            z.kill()
            raise
    require(lit_count == recipe["literal_bytes"] and lit.hexdigest() == recipe["literal_sha256"] and
            orig.hexdigest() == h["archive_sha256"], "Reconstructed original compressed stream failed SHA-256")


def publish_receipt(root):
    from star_qualification import validate_final_handoff
    base = root / DIRECTORY
    ready = read(base / "ready.json")
    h = check_ready(root, ready)
    result = validate_final_handoff(root, [h['slice_id']], unpublished_compact=True)
    require(result["representation"] == DIRECTORY, "Expected verified compact storage")
    receipt = {"schema_version":1,"status":"verified","slice_id":h["slice_id"],"archive_sha256":h["archive_sha256"],
               "pointer_sha256":digest(root / POINTER),"ready_sha256":digest(base/"ready.json"),"validation":result}
    put(base/"receipt.json",receipt)
    return receipt


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="command",required=True)
    prep=sub.add_parser("prepare")
    prep.add_argument("archive_root",type=Path)
    prep.add_argument("engine",type=Path)
    prep.add_argument("source_index",type=Path)
    for cmd in ("verify","export","enroll"):
        sub.add_parser(cmd).add_argument("archive_root",type=Path)
    args=p.parse_args()
    if args.command=="prepare":
        info=prepare(args.archive_root,args.engine,args.source_index)
    elif args.command=="enroll":
        info=enroll_sources(args.archive_root)
    elif args.command=="verify":
        info=publish_receipt(args.archive_root)
    else:
        emit(args.archive_root,sys.stdout.buffer)
        return
    print(json.dumps(info,sort_keys=True))


if __name__ == "__main__":
    main()
