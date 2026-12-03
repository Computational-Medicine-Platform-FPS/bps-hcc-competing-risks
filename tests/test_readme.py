import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_readme_lists_the_dvc_stages():
    """README.md's stage block matches dvc.yaml (make readme rewrites it)."""
    result = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "readme_stages.py"), "--check"],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
