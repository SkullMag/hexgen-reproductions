"""Match Dlocal's H3 guest environments against D's archived all-role pip freeze."""

from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import shlex
import time

from controller import ssh

REFERENCE_SLICE = "b0a8e538-4f7c-478c-8a44-b014a1aff735"
W1_LOCAL_SLICE = "261368b6-0b71-4964-b17e-abe883a4dc85"
REFERENCE_SHA = "b95d19b907ad69ffadb84591831537e83cea7bae2ea9a0aeec0273d68f952ef4"
DEPENDENCIES = ("idna", "openai", "wcwidth")
DLONG_DEPENDENCIES = DEPENDENCIES + ("cryptography", "modelscope-hub", "nvidia-cudnn-frontend")
COHORT_DEPENDENCIES = {
    "Dlocal-all-CERN": DEPENDENCIES,
    "Dlong-all-CERN": DLONG_DEPENDENCIES,
    "Dconfirm-all-CERN": DLONG_DEPENDENCIES + ("opentelemetry-api", "uv"),
}
HERE = Path(__file__).resolve().parent


def pins(current, required, allowed=DEPENDENCIES):
    current_set = set(current.splitlines())
    required_set = set(required.splitlines())
    changes = current_set.symmetric_difference(required_set)
    if any(
        line.split("==")[0] not in allowed or "==" not in line for line in changes
    ):
        raise ValueError(
            "Additional H3 Python packages differ from the archived environment: " + str(sorted(changes))
        )
    return sorted(required_set - current_set)


def match(stage, output, placement):
    grant = json.loads((stage.parent / "coordinator-assignment.json").read_bytes())
    plan = json.loads((stage.parent / "frozen-comparison/plan.json").read_bytes())
    if (
        plan["reference_slice_id"] != {"Dlocal-all-CERN":REFERENCE_SLICE,"Dlong-all-CERN":W1_LOCAL_SLICE,"Dconfirm-all-CERN":W1_LOCAL_SLICE}.get(grant["cohort"])
        or grant["slice_id"] != placement["slice_id"]
        or grant["cohort"] not in ("Dlocal-all-CERN","Dlong-all-CERN","Dconfirm-all-CERN")
        or grant["owner"] != "worker1_cd"
        or any(node["site"] != "CERN" for node in placement["nodes"].values())
    ):
        raise ValueError(
            "Expected the assigned all-CERN comparison against the archived D deployment"
        )
    expected = (HERE / "D-cross-h3-pip-freeze.txt").read_text()
    if sha256(expected.encode()).hexdigest() != REFERENCE_SHA:
        raise ValueError("Archived D package freeze is inconsistent")
    results = output / ("package-check-" + str(time.time_ns()))
    results.mkdir()
    roles = ("prefill", "decode-1", "decode-2")
    prefix = 'cd "$HOME/hexgen3-openr1" && '

    def one(role):
        directory = results / role
        directory.mkdir()

        def remote(name, command, timeout=90):
            result = ssh(
                stage,
                role,
                prefix + command,
                capture_output=True,
                text=True,
                timeout=timeout,
            )
            (directory / (name + ".stdout")).write_text(result.stdout)
            (directory / (name + ".stderr")).write_text(result.stderr)
            result.check_returncode()
            return result.stdout

        before = remote("freeze-before", ".venv/bin/pip freeze")
        allowed = COHORT_DEPENDENCIES[grant["cohort"]]
        install = pins(before, expected, allowed)
        if install:
            remote(
                "install",
                shlex.join(
                    [
                        ".venv/bin/pip",
                        "install",
                        "--disable-pip-version-check",
                        "--no-deps",
                        *install,
                    ]
                ),
                timeout=250,
            )
        after = remote("freeze-after", ".venv/bin/pip freeze")
        if after != expected:
            raise ValueError(f"Incomplete H3 package match on {role}")
        # Keep the original installer manifest. Replace the effective snapshot only after hashing the live environment.
        remote(
            "refresh-snapshot",
            "set -e\n"
            "if [ ! -e runtime-version.before-Dlocal-match.txt ]; then "
            "cp runtime-version.txt runtime-version.before-Dlocal-match.txt; fi\n"
            "tmp=$(mktemp .package-check.XXXXXX)\n"
            '.venv/bin/pip freeze > "$tmp"\n'
            f'echo "{REFERENCE_SHA}  $tmp" | sha256sum --check --status\n'
            'mv "$tmp" runtime-version.txt\nsha256sum runtime-version*.txt',
        )
        return {
            "before_sha256": sha256(before.encode()).hexdigest(),
            "expected_and_after_sha256": REFERENCE_SHA,
            "pip_install_no_deps": install,
            "observed_freeze_lines": len(after.splitlines()),
        }

    with ThreadPoolExecutor(max_workers=len(roles)) as pool:
        summary = dict(zip(roles, pool.map(one, roles)))
    receipt = results / "verified.json"
    receipt.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "slice_id": placement["slice_id"],
                "reference_slice_id": REFERENCE_SLICE,
                "comparison_reference_slice_id":plan["reference_slice_id"],
                "roles": summary,
                "utc_ns": time.time_ns(),
            },
            indent=2,
        )
        + "\n"
    )
    return receipt
