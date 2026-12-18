"""Read effective SGLang role settings directly from the archived launch logs."""
import ast
from hashlib import sha256
import json
from pathlib import Path
import re
import tarfile


def role_arguments(attempt):
    """Return {role: {ServerArgs option: value}} for every observed H3 compute role."""
    expected = set()
    for file in (attempt / "events").glob("*.jsonl"):
        with file.open() as stream:
            record = next((json.loads(line) for line in stream if line.strip()), None)
        if record is not None and record["role"] != "router":
            expected.add(record["role"])
    observed = captured_arguments((attempt / "lifecycle/engine").glob("capture-*/*.tgz"))
    if not expected or expected != observed.keys():
        raise ValueError(f"Compute journal roles {sorted(expected)} differ from effective args {sorted(observed)}")
    return observed


def captured_arguments(bundles):
    """Read reached startup configurations, including qualification runs that stopped before admission."""
    observed = {}
    for bundle in sorted(bundles):
        with tarfile.open(bundle) as tf:
            for member in tf:
                name = Path(member.name)
                if not member.isfile() or not re.fullmatch(r"(?:prefill(?:-\d+)?|ffn-\d+|attn)\.log", name.name):
                    continue
                for line in tf.extractfile(member):
                    prefix = b"server_args=ServerArgs("
                    if prefix not in line:
                        continue
                    raw = "ServerArgs(" + line.split(prefix, 1)[1].decode().strip()
                    # Python Enum repr in this release is not a Python literal. Preserve its actual string value.
                    raw = re.sub(r"<AFDPerspective\.[A-Z_]+: ('[^']+')>", r"\1", raw)
                    call = ast.parse(raw, mode="eval").body
                    if not isinstance(call, ast.Call) or call.args or not isinstance(call.func, ast.Name) or call.func.id != "ServerArgs":
                        raise ValueError("Malformed effective server settings")
                    args = {kw.arg: ast.literal_eval(kw.value) for kw in call.keywords}
                    if ("random_seed" not in args or type(args["random_seed"]) is not int
                            or len(args) != len(call.keywords) or None in args):
                        raise ValueError("Incomplete effective server settings")
                    if observed.setdefault(name.stem, args) != args:
                        raise ValueError(f"{name.stem} reported conflicting server settings")
    return observed


def fingerprints(left, right):
    if left.keys() != right.keys():
        raise ValueError("Serving role names differ across the two arms")
    results = {}
    for role in sorted(left):
        old, new = left[role], right[role]
        if old.keys() != new.keys():
            raise ValueError(f"{role} has different ServerArgs option names across arms")
        differences = {key: [old[key], new[key]] for key in sorted(old) if old[key] != new[key]}
        def digest(options):
            encoded = json.dumps(options, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
            return sha256(encoded).hexdigest()
        results[role] = {"observed_option_count": len(old), "baseline_sha256": digest(old),
                         "control_sha256": digest(new), "differences": differences,
                         "baseline_process_seed": old["random_seed"], "control_process_seed": new["random_seed"]}
    return results


def profile_arguments(scored, ordinary, detailed):
    """Compare materialized role settings and explicit seed plans on the sealed profile arms."""
    roots = {"scored": scored, "ordinary": ordinary, "detailed": detailed}
    settings, archives, missing_or_wrong = {}, {}, {}
    run_ids = set()
    for label, path in roots.items():
        manifest = json.loads((path / "manifest.json").read_bytes())
        if manifest["engine"] != "H3" or manifest["attempt_id"] != path.name:
            raise ValueError(f"Invalid H3 profile archive {path}")
        purpose = manifest.get("experiment_purpose", "matrix")
        if (label == "scored" and (purpose != "matrix" or manifest["detailed"])
                or label == "ordinary" and (manifest["detailed"] or (path != scored and purpose != "profile_control"))
                or label == "detailed" and (not manifest["detailed"] or not manifest.get("profile_request_id"))):
            raise ValueError(f"Attempt {path} does not have the required {label} profile role")
        run_ids.add((manifest["slice_id"], manifest["run_id"]))
        args = role_arguments(path)
        expected = {role for _, role in manifest["roles"]} - {"router", "stepmesh-scheduler"}
        if expected != args.keys():
            raise ValueError(f"Materialized SGLang roles differ from the declared placement in {path}")
        settings[label] = args
        declaration = manifest.get("h3_role_seeds")
        plan_sha = None
        if declaration:
            plan_path = Path(declaration["archive_path"])
            if plan_path.is_absolute() or ".." in plan_path.parts:
                raise ValueError(f"Invalid archived seed path in {path}")
            payload = (path / plan_path).read_bytes()
            plan_sha = sha256(payload).hexdigest()
            plan = json.loads(payload)
            if (plan_sha != declaration["sha256"] or declaration["role_seeds"] != plan["role_seeds"]
                    or plan["run_id"] != manifest["run_id"] or set(plan["role_seeds"]) != expected):
                raise ValueError(f"Manifest and archived seed binding differ in {path}")
            for role, options in args.items():
                if options["random_seed"] != plan["role_seeds"][role]:
                    missing_or_wrong[label + "/" + role] = {
                        "declared": plan["role_seeds"][role], "observed": options["random_seed"]}
        archives[label] = {
            "attempt_id": path.name,
            "archive_sha256_list": sha256((path / "SHA256SUMS").read_bytes()).hexdigest(),
            "seed_plan_sha256": plan_sha,
        }
    if len(run_ids) != 1:
        raise ValueError("H3 profile runtime comparison requires the same case and placement")
    before = fingerprints(settings["scored"], settings["ordinary"])
    pair = fingerprints(settings["ordinary"], settings["detailed"])
    return {
        "schema_version": 1,
        "archives": archives,
        "scored_to_ordinary": before,
        "ordinary_to_detailed": pair,
        "unmatched_declared_seeds": missing_or_wrong,
        "ordinary_detailed_settings_match": not any(row["differences"] for row in pair.values()),
        "scope": "Effective ServerArgs emitted by each launch role. A resident post-broadcast CPU/CUDA seed measurement, when present, is retained separately in its attempt archive.",
    }

def verify_profile_settings(scored, ordinary, detailed, dest):
    report = profile_arguments(scored, ordinary, detailed)
    dest.mkdir(parents=True, exist_ok=True)
    path = dest / (detailed.name + ".json")
    if path.exists():
        if json.loads(path.read_bytes()) != report:
            raise ValueError(f"Conflicting H3 argument readback at {path}")
    else:
        with path.open("x") as stream:
            json.dump(report, stream, indent=2)
            stream.write("\n")
    if not report["ordinary_detailed_settings_match"] or report["unmatched_declared_seeds"]:
        raise ValueError(f"H3 effective settings differ in the paired profile arms; see {path}")
    return path


if __name__ == "__main__":
    import argparse
    from audit import verify_hashes

    cli = argparse.ArgumentParser(description="Verify every effective H3 role argument in a matched profile pair")
    cli.add_argument("--durable", type=Path, required=True)
    cli.add_argument("--profile", type=Path, required=True, help="Sealed report naming scored, control and detailed archives")
    cli.add_argument("--output-dir", type=Path, help="Defaults to profiles/runtime-checks in the durable archive")
    args = cli.parse_args()
    profile = json.loads(args.profile.read_bytes())
    names = [profile[k] for k in ("scored_archive", "overhead_baseline_archive", "detailed_archive")]
    if any(n != Path(n).name or n in ("", ".", "..") for n in names):
        raise ValueError("Invalid attempt directory name in profile report")
    roots = [args.durable / "attempts" / n for n in names]
    for root in set(roots):
        verify_hashes(root)
    print(verify_profile_settings(*roots, args.output_dir or args.durable / "profiles/runtime-checks"))
