"""Read the currently selected campaign replays and distinguish the all-CERN placement."""
import json
from pathlib import Path

PLAN = Path(__file__).with_name("decision-tranche.json")


LONG_PLAN = PLAN.with_name("dlong-latency-plan.json")
CONFIRM_PLAN = PLAN.with_name("p99-confirmation-plan.json")
PLACEMENT_PLANS = {"Dlong": LONG_PLAN, "Dconfirm": CONFIRM_PLAN}


def placement_cases(path):
    return {row["run_id"]: row for row in json.loads(path.read_bytes())["cases"]}


def plan():
    return json.loads(PLAN.read_bytes())


def active(timing_lock):
    marker = timing_lock.with_suffix(timing_lock.suffix + ".decision-tranche")
    if not marker.exists():
        return False
    if marker.read_bytes() != PLAN.read_bytes():
        raise ValueError("Live timing lock and checked-out decision tranche disagree")
    return True


LENGTH_WORKLOADS = {128: "W1", 256: "L0256", 384: "L0384", 512: "L0512", 768: "L0768", 1024: "L1024"}


def length_case(length):
    return f"{LENGTH_WORKLOADS[length]}-r12-s20261202"


def enrolled_run(fleet, engine, case, purpose, enforce=True, star_assignment=None):
    if purpose=="star_factors":
        if fleet!="STAR" or star_assignment not in ("A","B"):
            raise ValueError("Expected a named STAR rank assignment")
        arm="H3fixed" if engine=="H3" else engine
        return f"Star{star_assignment}-{arm}-{case}"
    if purpose == "length_sweep":
        if fleet != "C" or case not in {length_case(length) for length in LENGTH_WORKLOADS}:
            raise ValueError("This input-length sweep requires one of the six frozen fleet C cases")
        return f"Clength-{'H3fixed' if engine == 'H3' else engine}-{case}"

    if purpose == "rate_sweep":
        if fleet != "C" or case not in {f"W1-r{rate:02d}-s20261202" for rate in (4, 8, 12, 16, 20)}:
            raise ValueError("This rate sweep is enrolled for the five fleet C W1 cases")
        return f"Crate-{'H3fixed' if engine == 'H3' else engine}-{case}"
    local = purpose == "placement_comparison"
    prefix = "Dlocal" if local and fleet == "D" else fleet
    version = "H3fixed" if engine == "H3" else engine
    if fleet == "D" and local:
        for cohort, path in PLACEMENT_PLANS.items():
            run_id = f"{cohort}-{version}-{case}"
            if run_id in placement_cases(path):
                return run_id
    run_id = f"{prefix}-{version}-{case}"
    if not enforce and not local:
        return run_id
    enrollment = plan()
    allowed = enrollment["conditional_placement_runs"] if local else enrollment["runs"]
    if purpose not in ("matrix", "placement_comparison") or run_id not in allowed:
        raise ValueError(f"{run_id} is outside the current decision tranche. See {PLAN.name}")
    return run_id
