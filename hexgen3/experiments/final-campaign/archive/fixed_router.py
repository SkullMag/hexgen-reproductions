"""Pinned streaming router and evidence required for a deployable HexGen-3 run."""
import json
import hashlib

from common import REVISION, digest

VERSION = "H3-fixed-stream-v1"
RELEASED = "H3-released-stream"
ARM = "H3fixed"
VARIANT = "hold_prefill_response"
SOURCE = "runtime/python/sglang/srt/disaggregation/mini_lb.py"
ORIGINAL_SHA = "002c339f915c43b1d400ed5235d608e2e698fe18eda5380c9bd12c855a8a28b3"
FIXED_SHA = "d71be8cef0481f828b5a0106332cffa697e1fb3b4f527546b98e7fc066dca758"
PATCH_SHA = "6085e50cad904be5c00de81f86ee8e06988c64ecefcae722b4e1366d2ac99645"


def arm(engine):
    return ARM if engine == "H3" else engine


def read(path):
    return json.loads(path.read_bytes())


def seed_plan(index, fleet, case, case_sha, run_id, rank_names):
    matched = [r for r in read(index)["attempts"] if (r["fleet"], r["case_id"]) == (fleet, case["case_id"])]
    if matched:
        original, = matched
        if original["frozen_case_sha256"] != case_sha or set(original["materialized_role_seeds"]) != set(rank_names):
            raise ValueError("Released-router seed comparator has different inputs or roles")
        return {"schema_version": 1, "run_id": run_id, "source_attempt_id": original["attempt_id"],
                "source_sha256_list": original["sha256sums_digest"], "role_seeds": original["materialized_role_seeds"],
                "seed_source": "released-router matched case"}
    return frozen_role_seeds(case, case_sha, run_id, rank_names)


def frozen_role_seeds(case, case_sha, run_id, rank_names):
    seeds = {name: int.from_bytes(hashlib.sha256(f"{case['seed']}/{name}".encode()).digest()[:4], "big")
             for name in sorted(rank_names)}
    return {"schema_version": 1, "run_id": run_id, "source_case_sha256": case_sha,
            "seed_source": "frozen arrival seed and logical role", "role_seeds": seeds}


def require_fields(actual, expected, subject):
    for key, value in expected.items():
        if actual.get(key) != value or type(actual.get(key)) is not type(value):
            raise ValueError(f"{subject} has an unexpected {key}")


def check_receipt(receipt, fleet, slice_id, lookup):
    require_fields(receipt, {"engine": "H3", "engine_version": VERSION, "fleet": fleet, "slice_id": slice_id,
                             "status": "qualified", "model_revision": REVISION, "precision": "fp16",
                             "router_source_sha256": FIXED_SHA, "router_patch_sha256": PATCH_SHA,
                             "response_path_variant": VARIANT, "buffered_response": False}, "Fixed router receipt")
    evidence = {}
    for key in ("fixed_router_apply", "fixed_router_patch", "fixed_router_stream", "candidate_smoke", "candidate_headroom"):
        ref = receipt["evidence"].get(key)
        if not ref:
            raise ValueError(f"Fixed router receipt lacks {key}")
        source = lookup(key, ref)
        if digest(source) != ref["sha256"]:
            raise ValueError(f"Fixed router evidence changed for {key}")
        evidence[key] = source
    role = "prefill" if fleet == "D" else "prefill-1"
    if digest(evidence["fixed_router_patch"]) != PATCH_SHA:
        raise ValueError("Fixed router patch differs from the three matched replays")
    applied = read(evidence["fixed_router_apply"])
    require_fields(applied, {"slice_id": slice_id, "router_role": role, "action": "apply", "returncode": 0,
                             "source": SOURCE, "expected_before": ORIGINAL_SHA, "expected_after": FIXED_SHA,
                             "patch_sha256": PATCH_SHA}, "Live router installation")
    if applied["stdout"].splitlines() != [f"{s}  {SOURCE}" for s in (ORIGINAL_SHA, FIXED_SHA)]:
        raise ValueError("Fixed router installation lacks both observed source hashes")
    stream = read(evidence["fixed_router_stream"])
    require_fields(stream, {"engine_version": VERSION, "slice_id": slice_id, "router_role": role,
                            "router_source_sha256": FIXED_SHA, "smoke_reference_tokens_matched": 25,
                            "headroom_successful_requests": 12, "observed_first_token": True,
                            "observed_multiple_content_chunks": True}, "Streaming qualification")
    for mode, requests in (("smoke", 3), ("headroom", 12)):
        result = read(evidence["candidate_" + mode])
        require_fields(result, {"mode": mode, "engine": "hexgen3", "dtype": "float16", "slice_id": slice_id,
                                "passed": True, "requests": requests, "successful_requests": requests,
                                "attempt_id": stream[mode + "_attempt_id"]}, "Fixed router " + mode)
        if result["utc_ns"] <= applied["ended_utc_ns"]:
            raise ValueError("Qualification predates the fixed router installation")
    return role


def check_runtime(root, manifest, role):
    host = read(root / "lifecycle" / (role + "-effective.json"))
    require_fields(host, {k: manifest[k] for k in ("attempt_id", "run_id")}, "Router process inventory")
    files = [v["sha256"] for name, v in host["runtime_files"].items() if name.endswith("/hexgen3-openr1/" + SOURCE)]
    pids = [p["pid"] for p in host["effective_processes"] if "sglang.srt.disaggregation.mini_lb" in p["argv"]
            and p["env"].get("HEXGEN_ATTEMPT_ID") == manifest["attempt_id"]]
    if files != [FIXED_SHA] or len(pids) != 1:
        raise ValueError("Running router lacks its pinned file or attempt-specific process")


def verify_archived(root, manifest):
    require_fields(manifest, {"engine": "H3", "engine_version": VERSION, "response_path_variant": VARIANT,
                              "buffered_response": False, "router_source_sha256": FIXED_SHA,
                              "router_patch_sha256": PATCH_SHA}, "Fixed router attempt")
    case = f"{manifest['workload']}-r{manifest['rate_rpm']:02d}-s{manifest['seed']}"
    prefix = manifest["fleet"]
    if manifest.get("experiment_purpose") == "placement_comparison":
        from placement_cohorts import require_cern_local
        require_cern_local(read(root / "placement.json"))
        expected_prefix = {"W1": "Dlocal", "W2": "Dlong", "W3": "Dlong"}.get(manifest["workload"])
        if (manifest["seed"] in (20261203, 20261204) and manifest["rate_rpm"] == 20
                and manifest["workload"] in ("W1", "W2")):
            expected_prefix = "Dconfirm"
        if (prefix != "D" or not expected_prefix
                or manifest.get("placement_cohort_name") != expected_prefix + "-all-CERN"):
            raise ValueError("Unexpected placement cohort for the all-CERN comparison")
        prefix = expected_prefix
    if manifest.get("experiment_purpose")=="star_factors":
        if prefix!="STAR" or manifest["window_s"]!=300 or manifest.get("star_assignment") not in ("A","B"):
            raise ValueError("Unexpected fixed STAR assignment")
        prefix="Star"+manifest["star_assignment"]
    sweep_prefixes = {"rate_sweep": "Crate", "length_sweep": "Clength"}
    if manifest.get("experiment_purpose") in sweep_prefixes:
        if prefix != "C" or manifest["window_s"] != 300:
            raise ValueError("Unexpected fleet or window for the fleet C sweep")
        prefix = sweep_prefixes[manifest["experiment_purpose"]]
    if manifest["run_id"] != f"{prefix}-{ARM}-{case}":
        raise ValueError("Unexpected fixed-router run ID")
    receipt = read(root / "qualifications/deployment.json")
    index = read(root / "qualifications/evidence-index.json")
    def lookup(key, ref):
        item = index[key]
        path = (root / item["archive_path"]).resolve()
        if item["sha256"] != ref["sha256"] or not path.is_relative_to((root / "qualifications/files").resolve()):
            raise ValueError(f"Invalid archived fixed-router evidence for {key}")
        return path
    role = check_receipt(receipt, manifest["fleet"], manifest["slice_id"], lookup)
    check_runtime(root, manifest, role)
    if (root / "lifecycle/router-prestart.sha256").read_text().strip() != f"{FIXED_SHA}  {SOURCE}":
        raise ValueError("Fixed router prestart witness differs")
    from h3_runtime import role_arguments
    recorded = {r: args["random_seed"] for r, args in role_arguments(root).items()}
    seed_path = root / "qualifications/h3-role-seeds.json"
    if (digest(seed_path) != manifest["h3_role_seeds"]["sha256"]
            or recorded != manifest["h3_role_seeds"]["role_seeds"] or recorded != read(seed_path)["role_seeds"]):
        raise ValueError("Effective fixed router worker seeds differ from the frozen role plan")
    if prefix in ("Dlong", "Dconfirm"):
        enrollment = root / "lifecycle/decision-tranche.json"
        if digest(enrollment) != manifest["decision_tranche_sha256"]:
            raise ValueError("Archived long-workload enrollment changed")
        selected = [row for row in read(enrollment)["cases"] if row["run_id"] == manifest["run_id"]]
        if len(selected) != 1 or selected[0]["role_seeds"] != read(seed_path) or selected[0]["case_sha256"] != manifest["case_sha256"]:
            raise ValueError("Archived fixed H3 role seeds or case differ from enrollment")
