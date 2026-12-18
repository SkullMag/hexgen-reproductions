"""Recover every SGLang ServerArgs field and process seed directly from the captured role logs."""

import argparse
import ast
import hashlib
import json
from pathlib import Path
import re
import tarfile

GPU_ROLES = {"prefill-0", "prefill-1", "ffn-0", "ffn-1", "attn"}
SEED_MARKER = b"Campaign TP seed applied "


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def parse(raw):
    text = raw.decode().strip().split("ServerArgs(", 1)[1]
    # The pinned release emits one non-literal repr for the attention/FFN enum.
    text = re.sub(r"<AFDPerspective\.AFD_PERSPECTIVE_(?:ATTN|FFN): ('(?:attn|ffn)')>", r"\1", text)
    expr = ast.parse("ServerArgs(" + text, mode="eval").body
    if (
        not isinstance(expr, ast.Call)
        or expr.args
        or not isinstance(expr.func, ast.Name)
        or expr.func.id != "ServerArgs"
    ):
        raise ValueError("Unexpected SGLang argument representation")
    fields = {kw.arg: ast.literal_eval(kw.value) for kw in expr.keywords}
    if None in fields or len(fields) != len(expr.keywords) or type(fields.get("random_seed")) is not int:
        raise ValueError("Duplicate, unpacked or missing effective SGLang arguments")
    return fields


def seed_readback(rows, config, attempt):
    expected = {}
    for role, args in config.items():
        ranks = range(args["tp_size"]) if role in ("attn", "prefill") else (int(role.split("-")[1]),)
        source = role if role in ("attn", "prefill") else role.split("-")[0] + "-0"
        for rank in ranks:
            expected[(role, rank)] = config[source]["random_seed"]
    seen = set()
    for row in rows:
        key = row["role"], row["tp_rank"]
        if key not in expected or key in seen or row["attempt_id"] != attempt or row["role"] != row["source_role"]:
            raise ValueError(f"Unexpected tensor-parallel seed witness for {key}")
        args = config[row["role"]]
        if (
            row["schema_version"] != 1
            or row["event"] != "tp_seed_applied"
            or row["pid"] <= 0
            or row["pp_rank"] != 0
            or row["tp_size"] != args["tp_size"]
            or row["broadcast_source_global_rank"] != 0
            or row["server_args_random_seed"] != args["random_seed"]
            or any(row[k] != expected[key] for k in ("broadcast_seed", "torch_cpu_initial_seed", "torch_cuda_initial_seed"))
        ):
            raise ValueError(f"TP seed, broadcast or device readback mismatch for {key}")
        seen.add(key)
    return {
        "complete": seen == set(expected),
        "observed": rows,
        "ranks_without_post_initialization_witness": [
            {"role": r, "tp_rank": n} for r, n in sorted(expected.keys() - seen)
        ],
    }


def recover(attempt):
    if (attempt / "qualification/summary.json").is_file():
        record = attempt / "qualification/summary.json"
        meta = json.loads(record.read_bytes())
        if (meta["attempt_id"], meta["engine"], meta["dtype"]) != (attempt.name, "hexgen3", "float16"):
            raise ValueError("Expected a scoped FP16 H3 qualification")
        evidence = {"qualification_summary_sha256": sha(record)}
        captures = attempt
    else:
        meta = json.loads((attempt / "manifest.json").read_bytes())
        if (meta["attempt_id"], meta["engine"], meta["precision"]) != (attempt.name, "H3", "fp16"):
            raise ValueError("Expected a scoped FP16 H3 measurement")
        evidence = {"qualified_deployment_sha256": sha(attempt / "qualifications/deployment.json")}
        captures = attempt / "lifecycle/engine"
    # A three-GPU slice has an unsharded A40 prefill. Determine the roster from
    # the archived per-VM captures so missing or mislabeled role logs still fail.
    vm_names = {path.stem for path in captures.glob("capture-*/*.tgz")}
    gpu_roles = (GPU_ROLES - {"prefill-0","prefill-1"} | {"prefill"}
                 if "prefill" in vm_names else GPU_ROLES)
    config, sources, archives, applied = {}, {}, {}, []
    for path in sorted(captures.glob("capture-*/*.tgz")):
        with tarfile.open(path) as tar:
            for member in tar:
                name = Path(member.name).name
                role = name.removesuffix(".log")
                if (
                    not member.isfile()
                    or Path(member.name).parts != (attempt.name, name)
                    or role not in gpu_roles
                ):
                    continue
                for line_number, line in enumerate(tar.extractfile(member), 1):
                    if SEED_MARKER in line:
                        row = json.loads(line.split(SEED_MARKER, 1)[1])
                        applied.append({
                            **row, "source_role": role, "source_archive": str(path.relative_to(attempt)),
                            "source_member": member.name, "source_line": line_number,
                            "line_sha256": hashlib.sha256(line).hexdigest(),
                        })
                        continue
                    if b"ServerArgs(" not in line:
                        continue
                    conf = parse(line)
                    if role in config and config[role] != conf:
                        raise ValueError(f"Conflicting effective argument records on {role}")
                    config[role] = conf
                    relative = str(path.relative_to(attempt))
                    if relative not in archives:
                        archives[relative] = sha(path)
                    sources.setdefault(role, []).append(
                        {
                            "source_archive": str(path.relative_to(attempt)),
                            "source_member": member.name,
                            "source_line": line_number,
                            "line_sha256": hashlib.sha256(line).hexdigest(),
                        }
                    )
    if set(config) != gpu_roles:
        raise ValueError(f"Missing role argument records: {gpu_roles - set(config)}")
    return {
        "schema_version": 1,
        "source_attempt_id": attempt.name,
        "slice_id": meta["slice_id"],
        **evidence,
        "role_seeds": {r: config[r]["random_seed"] for r in sorted(config)},
        "roles": config,
        "sources": sources,
        "archive_sha256": archives,
        **({"tp_seed_readback": seed_readback(applied, config, attempt.name)} if applied else {}),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--attempt", type=Path, required=True)
    p.add_argument("--baseline", type=Path, help="Previously recovered control from the same slice")
    p.add_argument(
        "--resident-plan",
        type=Path,
        help="Validate all observed changes against the requested A configuration",
    )
    p.add_argument("--afd-microbatches", type=int, choices=(1, 2))
    p.add_argument(
        "--batch-one", action="store_true", help="Matched diagnostic with one admitted attention request"
    )
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--require-applied", action="store_true", help="Require post-broadcast CPU and CUDA seed witnesses from every TP process")
    a = p.parse_args()
    if a.resident_plan and (not a.baseline or a.afd_microbatches is None):
        p.error("--resident-plan requires the source control and actual configured AFD count")
    report = recover(a.attempt)
    if a.resident_plan and "tp_seed_readback" not in report:
        report["tp_seed_readback"] = seed_readback([], report["roles"], a.attempt.name)
    if a.baseline:
        old = json.loads(a.baseline.read_bytes())
        if old["slice_id"] != report["slice_id"] or set(old["roles"]) != set(report["roles"]):
            raise ValueError("Compared different slices or role sets")
        changed = {}
        for role, args in report["roles"].items():
            before = old["roles"][role]
            if set(args) != set(before):
                raise ValueError(f"Effective server argument schema changed for {role}")
            changed[role] = {
                key: {"before": before[key], "after": value}
                for key, value in args.items()
                if before[key] != value
            }
        report["compared_to"] = {
            "source_attempt_id": old["source_attempt_id"],
            "source_sha256": sha(a.baseline),
        }
        report["changed_fields_by_role"] = changed
        if a.resident_plan:
            plan = json.loads(a.resident_plan.read_bytes())
            bound = plan["server_seed_control"]
            if (
                bound["source_attempt_id"] != old["source_attempt_id"]
                or bound["source_evidence_sha256"] != sha(a.baseline)
                or bound["role_seeds"] != old["role_seeds"]
            ):
                raise ValueError("Resident seed map differs from its source control")
            unexpected = {}
            for role, actual in report["roles"].items():
                expected = old["roles"][role].copy()
                kind = "attention" if role == "attn" else role.split("-")[0]
                if kind == "attention":
                    expected["tp_size"] = plan.get("attention_tp", 1)
                    if a.batch_one:
                        expected["max_running_requests"] = 1
                if kind == "prefill" and "prefill_attention_backend" in plan:
                    expected["attention_backend"] = plan["prefill_attention_backend"]
                if kind != "prefill":
                    expected["afd_mirco_batch"] = a.afd_microbatches
                for suffix, field in (
                    ("static_fraction", "mem_fraction_static"),
                    ("cache_tokens", "max_total_tokens"),
                ):
                    if kind + "_" + suffix in plan:
                        expected[field] = plan[kind + "_" + suffix]
                unexpected[role] = {
                    k: {"expected": expected[k], "observed": v}
                    for k, v in actual.items()
                    if v != expected[k]
                }
            report["resident_plan_sha256"] = sha(a.resident_plan)
            report["unexpected_effective_fields"] = unexpected
    with a.output.open("x") as stream:
        json.dump(report, stream, indent=2, sort_keys=True)
        stream.write("\n")
    if (any(report.get("unexpected_effective_fields", {}).values())
            or a.require_applied and not report.get("tp_seed_readback", {}).get("complete")):
        raise SystemExit(2)


if __name__ == "__main__":
    main()
