"""Shared constants, report I/O and frozen S2 inference for the unified planner."""
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np


HERE = Path(__file__).resolve().parent
WORKSPACE = Path(os.environ.get("S2_WORKSPACE", HERE.parents[2] / "Shmin_ConDexScale"))
OPENING = ("open_start", "opening", "opening_late", "open_done", "hold_final")
REVISION = "9f42d939c031835cecb5735c0a935d27bb62f29f"
# Reference paper_free.PaperFreeProblem and native Panda tip/pad geometry.
TOOLS = {"P": dict(type="point", friction=0.8, force_limit_n=40.0),
         "G": dict(type="gripper", friction=0.8, force_limit_n=18.0, aperture_m=0.07996)}


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    with temporary.open("w") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False,
                  default=lambda val: val.tolist() if isinstance(val, (np.ndarray, np.generic))
                  else _unsupported(val))
        stream.write("\n")
    temporary.replace(path)


def _unsupported(value):
    raise TypeError(f"Cannot serialize {type(value).__name__}")


def predict_condex(episode, source, prediction_file, *, bottom_decode=False):
    from condex_proposals import LEARNING, load_condex
    command = [os.environ.get("S2_TORCH_PYTHON", sys.executable), str(LEARNING / "predict.py"),
               "--output", str(prediction_file)]
    if bottom_decode:
        command.append("--s2-bottom-decode")
    subprocess.run(command, check=True)
    report = load_condex(prediction_file, episode, source)
    if bottom_decode != (report.get("decode_policy") == "base_third_slot_bottom"):
        raise ValueError("Unexpected network decode policy")
    return report
