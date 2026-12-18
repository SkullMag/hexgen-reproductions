"""Durable archive publication for the 39 parallel campaign arms, independent of the live controller."""

import argparse
import datetime as dt
import fcntl
import hashlib
import json
import os
import re
import shutil
import sys
import time
from pathlib import Path

from star_pack import atomic_bytes, check_seal, digest, package, put, require, stream_members
from star_verify import FLEET, INDEX_SHA, QUEUE_SHA, audit, enrolled, read


def utc():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def rel(root, p):
    return p.relative_to(root).as_posix()


def blob(durable, aid, kind="attempts"):
    return durable / kind / aid / "raw.tar.zst"


def footprint(s):
    return {
        k: v
        for k, v in s.items()
        if k in ("attempt_id", "archive_sha256", "compressed_bytes", "logical_bytes", "regular_files")
    }


def verified(durable, source, aid, cell, rebuild):
    base = durable / "summaries" / aid
    receipt = base / "receipt.json"
    raw = blob(durable, aid)
    if receipt.is_file() and not rebuild:
        r = read(receipt)
        require(
            r["status"] == "verified"
            and r["verified"]
            and r["attempt_id"] == aid
            and r["run_id"] == cell["run_id"]
            and raw.is_file()
            and raw.stat().st_size == r["compressed_bytes"]
            and (
                "source_audit_sha256" not in r
                or digest(raw.parent / "source-audit.json") == r["source_audit_sha256"]
            )
            and digest(base / "summary.json") == r["summary_sha256"]
            and digest(base / "request-outcomes.jsonl") == r["outcomes_sha256"],
            f"Published receipt, summary or pack length changed at {aid}",
        )
        return r
    if not raw.is_file():
        package(source, raw)
    seal = source / "SHA256SUMS"
    summary, rows = audit(durable, raw, aid, cell, digest(seal) if seal.is_file() else None)
    origin_file = source.parent / f"{aid}-audit/summary.json"
    retained = raw.parent / "source-audit.json"
    if origin_file.exists() and not retained.is_file():
        atomic_bytes(retained, origin_file.read_bytes())
    if retained.is_file():
        origin = read(retained)
        require(
            (
                origin["run_id"],
                origin["attempt_id"],
                origin["offered"],
                origin["outcome_counts"],
                origin["case_sha256"],
            )
            == (summary["run_id"], aid, summary["offered"], summary["outcome_counts"], summary["case_sha256"])
            and origin["archive_sha256sums_digest"] == summary["sha256sums_digest"],
            f"Engine seal accounting disagrees with independent replay at {aid}",
        )
    anchors = [
        read(path.parent / "summary.json")
        for path in (durable / "summaries").glob("*/receipt.json")
        if path.parent.name != aid
    ]
    check_physical_cohort([summary, *anchors])
    # Existing receipts anchor unattended regeneration against the previously approved raw bytes and derived files.
    summary_bytes = (json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()
    rows_bytes = b"".join((json.dumps(r, sort_keys=True, allow_nan=False) + "\n").encode() for r in rows)
    summary_sha = hashlib.sha256(summary_bytes).hexdigest()
    outcomes_sha = hashlib.sha256(rows_bytes).hexdigest()
    if receipt.is_file():
        prior = read(receipt)
        require(
            prior["archive_sha256"] == summary["archive_sha256"]
            and prior["sha256sums_digest"] == summary["sha256sums_digest"]
            and prior["summary_sha256"] == summary_sha
            and prior["outcomes_sha256"] == outcomes_sha
            and ("source_audit_sha256" not in prior or digest(retained) == prior["source_audit_sha256"]),
            f"Packed replay or regenerated results have changed since verification at {aid}",
        )
    atomic_bytes(base / "summary.json", summary_bytes)
    atomic_bytes(base / "request-outcomes.jsonl", rows_bytes)
    r = {
        k: summary[k]
        for k in (
            "attempt_id",
            "run_id",
            "assignment",
            "engine",
            "slice_id",
            "archive_sha256",
            "sha256sums_digest",
            "compressed_bytes",
            "logical_bytes",
            "regular_files",
            "offered",
            "full_responses",
        )
    }
    r.update(
        status="verified",
        verified=True,
        archive=rel(durable, raw),
        summary=rel(durable, base / "summary.json"),
        outcomes=rel(durable, base / "request-outcomes.jsonl"),
        receipt=rel(durable, receipt),
        summary_sha256=summary_sha,
        outcomes_sha256=outcomes_sha,
        verified_utc=read(receipt)["verified_utc"] if receipt.is_file() else utc(),
    )
    if retained.is_file():
        r["source_audit_sha256"] = digest(retained)
        r["source_audit"] = rel(durable, retained)
    put(receipt, r)
    return r


def tree_signature(path):
    if path.is_file():
        return digest(path)
    require(path.is_dir(), f"Missing evidence at {path}")
    files = {}
    for p in sorted(path.rglob("*")):
        require(not p.is_symlink(), f"Evidence contains symlink {p}")
        if p.is_file():
            files[rel(path, p)] = digest(p)
    require(files, f"Empty evidence at {path}")
    return hashlib.sha256(json.dumps(files, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def evidence_path(durable, s):
    require(
        isinstance(s, str) and s and not Path(s).is_absolute() and ".." not in Path(s).parts,
        "Evidence reference must be durable-relative",
    )
    p = (durable / s).resolve()
    require(p.is_relative_to(durable.resolve()) and p.exists(), f"Unretained evidence {s}")
    return p


def partial(durable, source, marker, aid, rebuild):
    raw = blob(durable, aid, "partial-attempts")
    receipt = raw.parent / "receipt.json"
    if receipt.is_file() and not rebuild:
        r = read(receipt)
        require(
            raw.is_file() and raw.stat().st_size == r["compressed_bytes"],
            f"Partial archive missing for {aid}",
        )
        return r
    if not raw.is_file():
        require(source.is_dir(), f"Missing marked partial {aid}")
        package(source, raw)
    hashes, values, sizes = stream_members(raw)
    require(hashes, "Empty partial capture")
    if "SHA256SUMS" in values:
        check_seal(hashes, values)
    if source.exists() and not receipt.is_file():
        original = {rel(source, p): digest(p) for p in source.rglob("*") if p.is_file()}
        require(original == hashes, "Partial compressed copy differs from source")
    spool = raw.parent / "spool-receipt.json"
    old = read(receipt) if receipt.is_file() else read(spool) if spool.is_file() else {}
    raw_sha = digest(raw)
    require(not old or old["archive_sha256"] == raw_sha, "Partial archive differs from prior readback")
    if (raw.parent / "members.json").is_file():
        require(read(raw.parent / "members.json") == hashes, "Member digests differ from guest readback")
    put(raw.parent / "members.json", hashes)
    if marker.is_file():
        atomic_bytes(raw.parent / "source-failure.json", marker.read_bytes())
    failure_digest = digest(raw.parent / "source-failure.json")
    require(
        not old or old.get("failure_marker_sha256", failure_digest) == failure_digest,
        "Original failure disposition changed",
    )
    r = dict(
        attempt_id=aid,
        run_id=aid.rsplit("-m", 1)[0],
        status="retained failed attempt",
        archive=rel(durable, raw),
        archive_sha256=raw_sha,
        regular_files=len(sizes),
        compressed_bytes=raw.stat().st_size,
        member_hashes_sha256=digest(raw.parent / "members.json"),
        failure_marker_sha256=digest(raw.parent / "source-failure.json"),
        evidence=rel(durable, raw.parent / "source-failure.json"),
    )
    put(receipt, r)
    return r


def check_physical_cohort(summaries):
    base = None
    for s in summaries:
        gpu_map = {
            v["gpu_uuid"]: (v["host"], v["nic_pci"], v["gpu_pci"])
            for v in s["physical_assignment"].values()
            if v["gpu_uuid"]
        }
        fixed = [s["physical_assignment"][n] for n in ("prefill-1", "prefill-2", "decode-1", "decode-2", "loadgen")]
        current = [s["slice_id"], gpu_map, fixed]
        if base is None:
            base = current
        require(current == base, "Measured cells changed physical allocation, prefills, loadgen or data NICs")


def cycle(engine, durable, rebuild=False, closeout=False, ended=None):
    cells = enrolled(durable)
    byid = {c["run_id"]: c for c in cells}
    src = engine / "attempts"
    authorized = set()
    for p in src.glob("*-audit/summary.json"):
        aid = p.parent.name.removesuffix("-audit")
        if (src / aid / "SHA256SUMS").is_file():
            authorized.add(aid)
    # Guest-spooled captures arrive as two files. Reparse the local pack to earn a local receipt.
    for p in (durable / "attempts").glob("*/source-audit.json"):
        if (p.parent / "raw.tar.zst").is_file():
            authorized.add(p.parent.name)
    for p in (durable / "summaries").glob("*/receipt.json"):
        authorized.add(p.parent.name)
    errors = {}
    measured = []
    completed = {}
    for aid in sorted(authorized):
        rid = aid.rsplit("-m", 1)[0]
        try:
            require(rid in byid, f"Unenrolled scored attempt {rid}")
            item = verified(durable, src / aid, aid, byid[rid], rebuild)
            require(rid not in completed, f"More than one measured attempt {rid}")
            completed[rid] = item
            measured.append(item)
        except Exception as exc:
            errors[aid] = f"{type(exc).__name__}: {exc}"
    failures = []
    failed_markers = {p.name.removesuffix("-failed.json"): p for p in src.glob("*-failed.json")}
    for p in [
        *(durable / "partial-attempts").glob("*/receipt.json"),
        *(durable / "partial-attempts").glob("*/spool-receipt.json"),
    ]:
        failed_markers.setdefault(p.parent.name, src / f"{p.parent.name}-failed.json")
    for aid, marker in sorted(failed_markers.items()):
        try:
            require(aid.rsplit("-m", 1)[0] in byid, "Unknown partial arm")
            failures.append(partial(durable, src / aid, marker, aid, rebuild))
        except Exception as exc:
            errors[aid] = f"{type(exc).__name__}: {exc}"
    check_physical_cohort([read(durable / r["summary"]) for r in measured])
    exceptions_file = durable / "campaign/coverage-exceptions.json"
    e = read(exceptions_file) if exceptions_file.is_file() else []
    exceptions = {
        x["run_id"]: x for x in (e if isinstance(e, list) else e.get("coverage", e.get("cells", [])))
    }
    require(set(exceptions) <= set(byid), "Coverage exceptions include a different campaign")
    coverage = []
    evidence_hashes = {}
    for c in cells:
        entry = {
            k: c[k]
            for k in (
                "ordinal",
                "run_id",
                "assignment",
                "engine",
                "case_id",
                "input_tokens",
                "output_tokens",
                "rate_rpm",
                "offered",
            )
        }
        rid = c["run_id"]
        if rid in completed:
            entry.update(status="measured", attempt_id=completed[rid]["attempt_id"])
        elif rid in exceptions:
            ex = exceptions[rid]
            require(
                ex["status"] in {"unsupported", "failed qualification", "failed", "unavailable", "pending"}
                and ex["reason"]
                and ex["evidence"],
                "Unsubstantiated terminal exception",
            )
            refs = ex["evidence"] if isinstance(ex["evidence"], list) else [ex["evidence"]]
            for ref in refs:
                p = evidence_path(durable, ref)
                if closeout and ref not in evidence_hashes:
                    evidence_hashes[ref] = tree_signature(p)
            entry.update(status=ex["status"], reason=ex["reason"], evidence=ex["evidence"])
        else:
            entry["status"] = "pending"
        coverage.append(entry)
    index = {
        "schema_version": 1,
        "fleet": FLEET,
        "queue": "campaign/queue.json",
        "queue_sha256": QUEUE_SHA,
        "frozen_index": "frozen/index.json",
        "frozen_index_sha256": INDEX_SHA,
        "coverage": coverage,
        "verified_measured_attempts": measured,
        "failed_attempts": failures,
        "verification_errors": errors,
        "member_retrieval": "zstd -dc <archive> | tar -xOf - <member>",
        "member_checksums": "The SHA256SUMS member covers all original files except itself. The archive SHA256 protects the complete compressed file.",
    }
    index_path = durable / "reports/current/archive-index.json"
    put(index_path, index)
    put(
        durable / "campaign/archive-watcher/heartbeat.json",
        {
            "utc": utc(),
            "verified": len(measured),
            "enrolled": len(cells),
            "retained_partial": len(failures),
            "free_bytes": shutil.disk_usage(durable).free,
            "compressed_bytes": sum(r["compressed_bytes"] for r in measured + failures),
            "errors": errors,
        },
    )
    if closeout:
        require(not errors, f"Readback errors prevent closeout {errors}")
        registered = {r["attempt_id"] for r in measured + failures}
        spool_index = durable / "campaign/archive-watcher/guest-spool-status.json"
        if spool_index.is_file():
            spool = read(spool_index)
            missing = (set(spool["verified_on_guest"]) | set(spool["partial_on_guest"])) - registered
            require(
                not missing, f"Guest captures still awaiting durable canonical readback: {sorted(missing)}"
            )

        if src.is_dir():
            unknown = sorted(
                p.name
                for p in src.iterdir()
                if p.is_dir() and re.fullmatch(r"Star[AB]-.+-m\d+", p.name) and p.name not in registered
            )
            require(not unknown, f"Unretained active or failed attempts: {unknown}")
        pending = [e["run_id"] for e in coverage if e["status"] == "pending"]
        if pending:
            require(ended, "Pending arms require a documented campaign cutoff")
            p = evidence_path(durable, ended)
            evidence_hashes[ended] = tree_signature(p)
        for path in (durable / "frozen").rglob("*"):
            if path.is_file():
                evidence_hashes[rel(durable, path)] = digest(path)
        for source in (durable / "source/archive").glob("*"):
            if source.is_file():
                evidence_hashes[rel(durable, source)] = digest(source)
        qualification_capsules = []
        guest_handoff = {"status": "unavailable", "reason": "No retained guest qualification directory"}
        slice_ids = sorted({r["slice_id"] for r in measured})
        if not slice_ids:
            slice_ids = sorted(
                {
                    r.get("slice_id")
                    for p in (durable / "campaign/booking").glob("*/reservation.json")
                    if (r := read(p)).get("slice_id")
                }
            )

        if (durable / "qualification").is_dir():
            from star_qualification import rebuild_capsules, validate_final_handoff

            qualification_capsules = rebuild_capsules(durable)
            pointer = durable / "qualification/final-guest-handoff.json"
            if pointer.is_file():
                require(
                    read(pointer)["original_controller_root"] == "/home/ubuntu/star-campaign/engine",
                    "Handoff belongs to a different campaign on this allocation",
                )
            guest_handoff = validate_final_handoff(durable, slice_ids)
            missing = set(guest_handoff.get("working_attempt_ids", [])) - registered
            require(not missing, f"Final guest inventory includes unretained attempts: {sorted(missing)}")
        if measured and not ended:
            require(
                guest_handoff["status"] == "verified", "Final guest-to-archive reconciliation is outstanding"
            )
        if (durable / "reports/checkpoint-nfs").is_dir():
            from star_nfs import publish

            publish(durable, rebuild=True)
            nfs = durable / "reports/checkpoint-nfs/index.json"
            evidence_hashes[rel(durable, nfs)] = digest(nfs)

        if guest_handoff.get("representation") == "campaign/compact-handoff-v1":
            from star_compact import DIRECTORY, PAYLOADS, resolve_index
            source_index = resolve_index(durable, read(durable / DIRECTORY / "ready.json")["source_index_sha256"])
            for name in (rel(durable, source_index), *(DIRECTORY + "/" + key for key in (*PAYLOADS, "ready.json", "receipt.json"))):
                evidence_hashes[name] = digest(durable / name)

        for directory in (durable / "campaign/booking", durable / "qualification"):
            if directory.is_dir():
                evidence_hashes[rel(durable, directory)] = tree_signature(directory)
        issued = {
            "schema_version": 1,
            "status": "archive_verified",
            "verified_utc": utc(),
            "verified_count": len(measured),
            "pending_run_ids": pending,
            "cutoff_evidence": ended,
            "archive_index": rel(durable, index_path),
            "archive_index_sha256": digest(index_path),
            "retained_nonmeasured_and_input_hashes": evidence_hashes,
            "queue_sha256": QUEUE_SHA,
            "frozen_index_sha256": INDEX_SHA,
            "slice_ids": sorted({r["slice_id"] for r in measured}),
            "partials": len(failures),
            "qualification_capsules": qualification_capsules,
            "final_guest_handoff": guest_handoff,
        }
        put(durable / "campaign/archive-release-receipt.json", issued)
    return index


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--engine", type=Path, required=True)
    p.add_argument("--durable", type=Path, required=True)
    p.add_argument("--rebuild", action="store_true")
    p.add_argument("--closeout", action="store_true")
    p.add_argument(
        "--cutoff-evidence",
        help="Durable-relative retained disposition explicitly ending the live window; keep other cells pending.",
    )
    p.add_argument("--watch", action="store_true")
    p.add_argument("--interval-s", type=int, default=30)
    a = p.parse_args()
    a.durable = a.durable.resolve()
    a.engine = a.engine.resolve()
    require(
        not a.watch or not a.closeout and not a.rebuild,
        "Separate continuous publication from a full rebuild/closeout",
    )
    lock = a.durable / "campaign/archive-watcher/.lock"
    lock.parent.mkdir(parents=True, exist_ok=True)
    with lock.open("a") as f:
        while True:
            try:
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
                try:
                    out = cycle(a.engine, a.durable, a.rebuild or a.closeout, a.closeout, a.cutoff_evidence)
                finally:
                    fcntl.flock(f, fcntl.LOCK_UN)
                if not a.watch:
                    print(
                        json.dumps(
                            {
                                "verified": len(out["verified_measured_attempts"]),
                                "partial": len(out["failed_attempts"]),
                                "coverage": len(out["coverage"]),
                                "errors": out["verification_errors"],
                            }
                        )
                    )
                    return int(bool(out["verification_errors"]))
            except BlockingIOError:
                if not a.watch:
                    return 0
            except Exception as e:
                if not a.watch:
                    raise
                print(f"{utc()} {type(e).__name__}: {e}", file=sys.stderr, flush=True)
            time.sleep(max(1, a.interval_s))


if __name__ == "__main__":
    raise SystemExit(main())
