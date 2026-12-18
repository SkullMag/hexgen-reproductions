"""CPU-only checks. Exercise the real launch bundles without contacting FABRIC."""

import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import reproduce as cli


class CampaignTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.run_dir = Path(temp.name) / "run"

    def test_generated_workloads(self):
        from prepare_workloads import generate

        generate(self.run_dir)
        self.assertEqual(len(list(self.run_dir.glob("*/trace.jsonl"))), 13)
        self.assertEqual(len(list(self.run_dir.glob("pilot-*.jsonl"))), 8)
        with self.assertRaises(FileExistsError):
            generate(self.run_dir)

    def test_inputs_are_immutable(self):
        root = self.run_dir
        cli.prepare(root, "hexgen-final-test", "ncsa-gt")
        with self.assertRaises(FileExistsError):
            cli.prepare(root, "hexgen-final-test", "ncsa-gt")
        (root / "archive/frozen/pilot-W1.jsonl").write_bytes(b"")
        with self.assertRaisesRegex(ValueError, "Pilot changed"):
            cli.check(root / "archive", "ncsa-gt")

    def test_host_constraints(self):
        with self.assertRaises(ValueError):
            cli.profile_plan(
                "ncsa-gt", "hexgen-final-test", ["ncsa-w1", "gatech-w1", "gatech-w1", "gatech-w3"]
            )
        with self.assertRaises(ValueError):
            cli.profile_plan("fiu-mixed", "hexgen-final-test", ["fiu-w1", "fiu-w2", "fiu-w3", "ncsa-w4"])

    def test_release_requires_local_evidence(self):
        cli.prepare(self.run_dir, "hexgen-final-test", "ncsa-gt")
        with (
            patch.object(cli, "fabric") as live,
            patch.object(sys, "argv", ["reproduce", "release", str(self.run_dir)]),
        ):
            with self.assertRaises(FileNotFoundError):
                cli.main()
            live.assert_not_called()

    def test_guest_bundles(self):
        # Profile constants are loaded at process start just like the systemd service.
        for profile in cli.PROFILES:
            env = dict(os.environ, HEXGEN_PROFILE=profile)
            env.pop("HEXGEN_HOSTS", None)
            subprocess.run(
                [sys.executable, __file__, "--simulate", str(self.run_dir / profile)], env=env, check=True
            )


def simulate(root):
    from stage import placements, save, PROFILE
    from dispatch import Campaign
    import controller
    from next_cell import pending
    from star_pull import Guest

    cli.prepare(root, "hexgen-final-test", PROFILE)
    reservation = root / "reservation"
    plan = cli.read(reservation / "plan.json")
    ticket = dict(
        name=plan["slice_name"], slice_id="example", plan_sha256=cli.digest(reservation / "plan.json")
    )
    save(reservation / "reservation.json", ticket)
    save(root / "archive/campaign/booking/reservation-01/reservation.json", ticket)
    nodes = {}
    for idx, (node, member) in enumerate(zip(plan["nodes"], plan["networks"][0]["members"], strict=True), 1):
        models = node.get("components", [])
        nodes[node["name"]] = dict(
            address=member["address"],
            management_ip=f"192.0.2.{idx}",
            nic_pci="0000:01:00.0",
            username="ubuntu",
            site=node["site"],
            host=node["host"],
            gpu=models[0]["model"].removeprefix("GPU_") if models else None,
        )
    aliases = {
        key: dict(nodes[name], vm=name, gpu_index=idx) for key, (name, idx) in plan["rank_aliases"].items()
    }
    save(
        reservation / "placement.json",
        dict(
            **ticket,
            utc="2026-12-17T12:00:00+00:00",
            state="StableOK",
            nodes=dict(**aliases, loadgen=nodes["loadgen"]),
        ),
    )
    (placement,) = placements(reservation, "example")
    manifest = cli.public_manifest(plan, placement, root / "archive")
    assert manifest["scheduled"] == 3324 and "management_ip" not in repr(manifest)
    stage = root / "engine/stage-A"
    save(stage / "placement.json", placement)
    Guest(cli.read(root / "pull.json"), root / "archive")
    subprocess.run(
        [
            sys.executable,
            root / "archive/source/archive/star_watch.py",
            "--engine",
            root / "engine",
            "--durable",
            root / "archive",
        ],
        check=True,
    )
    for name in ("range-code", "qualification-seeds"):
        shutil.copytree(cli.INPUT / name, root / "inputs" / name)
    campaign = Campaign(dict(root=str(root), slice_id="example"))
    with campaign.proc_lock:
        from roles import ROLES, read_h3_role_seeds

        for mode in ("smoke", "headroom"):
            plan = cli.read(cli.INPUT / f"qualification-seeds/{mode}-startup-seeds.json")
            run_id = "StarA-H3fixed-FP16-example-" + mode
            path = root / f"{mode}.json"
            save(path, dict(plan, run_id=run_id))
            assert read_h3_role_seeds(path, run_id, ROLES) == plan["role_seeds"]
        from h3_resident_launcher import render

        script = render(
            controller.base.CERN / "launch-hexgen3.sh", campaign.h3_capacity("A"), placement["nodes"]
        )
        subprocess.run(["bash", "-n"], input=script, text=True, check=True)
        assert len(list(pending(campaign.durable, campaign.groups))) == 39
        pilots = campaign.pilots(1024, 256)
        assert sum(len(v.read_text().splitlines()) for v in pilots.glob("*.jsonl")) == 12
        for part in ("native", "h3"):
            args = SimpleNamespace(
                run_dir=stage,
                fleet="STAR",
                part=part,
                roles=None,
                range_prefetch_dir=root / "inputs/range-code",
                archive_code=cli.HERE / "archive",
                inputs=None,
                c_prefill_shard_owners=False,
                ram_backed=None,
            )
            result = SimpleNamespace(stdout='{"sha256":"mock"}', returncode=0)
            with (
                patch.object(controller.base, "ssh", return_value=result),
                patch.object(controller.base, "upload"),
            ):
                controller.stage(args)
            (bundle,) = stage.glob("stage-" + part + "-*")
            with tarfile.open(bundle / "gpu.tgz") as tar:
                names = set(tar.getnames())
                need = (
                    {
                        "launch-hexgen1.sh",
                        "launch-baseline.sh",
                        "stage-ranges.py",
                        "hexgen2/source/hexgen2/qwen_stage.py",
                        "hexgen1/source/hexgen/qwen/replay_worker.py",
                    }
                    if part == "native"
                    else {"launch-hexgen3.sh", "h3-trace.patch", "qwen-shared-expert.patch"}
                )
                assert need <= names, need - names
            if part == "native":
                with tarfile.open(bundle / "cpu.tgz") as tar:
                    assert "campaign-archive/guest_run.py" in tar.getnames()


if __name__ == "__main__":
    if sys.argv[1:2] == ["--simulate"]:
        simulate(Path(sys.argv[2]))
    else:
        unittest.main()
