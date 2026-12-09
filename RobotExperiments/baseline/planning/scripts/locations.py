"""Assets and demonstration inputs for the published S2 baseline."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "assets"
DATA = ROOT / "data"
MASSES = {"base": 1.0, "lid": 0.1}  # S2 scenario component masses in kilograms
