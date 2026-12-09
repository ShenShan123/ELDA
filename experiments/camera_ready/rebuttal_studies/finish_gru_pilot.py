"""Sequential post-training checks and all128 one-shot pilot attempts."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

from audit_frozen import HERE, sha, write
from gru_endpoint_pilot import OUT, now


def status(stage, **kw):
    obj = {"stage": stage, "updated_utc": now(), **kw}
    write(OUT / "pipeline_STATUS.json", obj)
    return obj


def main():
    status("waiting_for_training")
    deadline = time.monotonic() + 3 * 3600
    while True:
        if (OUT / "STOP_PIPELINE").exists():
            status("stopped_by_explicit_marker")
            return
        try:
            record = json.loads((OUT / "streaming_training_complete.json").read_text())
            if record["completed"] and (OUT / "training_complete.json").exists():
                break
        except (FileNotFoundError, json.JSONDecodeError):
            pass
        if time.monotonic() > deadline:
            raise TimeoutError("Training completion marker not found within3h")
        time.sleep(2)
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="2", MPLCONFIGDIR="/tmp/elda_rebuttal_mpl")
    steps = [("cache_parity", "run_gru_streaming.py", ["verify"]),
             ("generating", "gru_endpoint_pilot.py", ["sample", "--workers", "16"]),
             ("evaluating", "evaluate_gru_pilot.py", ["evaluate"]),
             ("independent_audit", "evaluate_gru_pilot.py", ["audit"]),
             ("plotting", "plot_gru_pilot.py", [])]
    commands = []
    for stage, script, args in steps:
        status(stage)
        command = [sys.executable, "-u", str(HERE / script), *args]
        commands.append({"stage": stage, "command": command, "script_sha256": sha(HERE / script)})
        write(OUT / "pipeline_commands.json", commands)
        with (OUT / f"{stage}.log").open("w") as handle:
            result = subprocess.run(command, env=env, stdout=handle, stderr=subprocess.STDOUT)
        if result.returncode:
            status("failed", action=stage, exit_code=result.returncode, log=str(OUT / f"{stage}.log"))
            raise RuntimeError(f"{stage} failed; inspect the retained log")
    obj = status("complete", attempts=128, all_requested_attempts_retained=True, independent_audit_passed=True)
    write(OUT / "STATUS.json", obj)
    print(json.dumps(obj), flush=True)


if __name__ == "__main__":
    main()
