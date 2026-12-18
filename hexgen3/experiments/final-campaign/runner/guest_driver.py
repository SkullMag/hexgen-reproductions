"""Stage and run the FP16 campaign entirely on its load generator."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from stage import placements, save, HERE


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("config", type=Path)
    args = p.parse_args()
    config = json.loads(args.config.read_bytes())
    root = Path(config["root"])
    engine = root / "engine"
    reservation = root / "coordinator/reservation-01"
    # The guest owns both driver installation and the native stage.
    for placement in placements(reservation, config["slice_id"]):
        save(engine / ("stage-" + placement["star_assignment"]) / "placement.json", placement)
    stage = engine / "stage-A"
    if not (engine / "native-stage.json").is_file():
        stagecmd = [
            sys.executable,
            HERE / "stage.py",
            "--workspace",
            engine,
            "--reservation",
            reservation,
            "--range-code",
            root / "inputs/range-code",
            "--sid",
            config["slice_id"],
        ]
        subprocess.run(stagecmd, check=True)
    from hardware import capture

    capture(root)
    schedule = HERE / "dispatch.py"
    if not schedule.is_file():
        raise FileNotFoundError(schedule)
    os.execv(sys.executable, [sys.executable, str(schedule), str(args.config.resolve())])


if __name__ == "__main__":
    main()
