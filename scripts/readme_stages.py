"""
Write the pipeline diagram and stage table of README.md from dvc.yaml, between
the <!-- stages:start --> and <!-- stages:end --> markers, so the README cannot
drift from the pipeline. With --check, only report whether it is up to date
(tests/test_readme.py runs that).

    pixi run python scripts/readme_stages.py [--check]
"""

import argparse
import pathlib
import re
import sys

import yaml

ROOT = pathlib.Path(__file__).resolve().parents[1]
START, END = "<!-- stages:start -->", "<!-- stages:end -->"


def stages():
    """dvc.yaml stages as (name, script, outputs, upstream stages)."""
    raw = yaml.safe_load((ROOT / "dvc.yaml").read_text())["stages"]
    data = yaml.safe_load((ROOT / "params.yaml").read_text())["general_params"]
    folder = data["repo_data_folder"].removeprefix("./").rstrip("/")

    def path(p):
        return p.replace("${general_params.repo_data_folder}", folder).rstrip("/")

    outs = {path(o): name for name, s in raw.items() for o in s.get("outs", [])}
    rows = []
    for name, s in raw.items():
        script = next(w for w in s["cmd"].split() if w.endswith(".py"))
        up = sorted(
            {
                src
                for d in s.get("deps", [])
                for o, src in outs.items()
                if path(d) == o or path(d).startswith(o + "/")
            }
        )
        rows.append((name, script, [path(o) for o in s.get("outs", [])], up))
    return rows


def block():
    rows = stages()
    lines = [START, "", "```mermaid", "flowchart TD"]
    lines += [f"  {up} --> {name}" for name, _, _, ups in rows for up in ups]
    lines += ["```", "", "| Stage | Script | Writes |", "|---|---|---|"]
    lines += [
        f"| {name} | `{script}` | {', '.join(f'`{o}`' for o in outs)} |"
        for name, script, outs, _ in rows
    ]
    return "\n".join(lines + ["", END])


def updated(readme: str) -> str:
    pattern = re.compile(re.escape(START) + ".*?" + re.escape(END), re.S)
    if not pattern.search(readme):
        raise ValueError(f"README.md has no {START} ... {END} block")
    return pattern.sub(lambda _: block(), readme)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    readme = ROOT / "README.md"
    text = readme.read_text()
    new = updated(text)
    if args.check:
        sys.exit(0 if new == text else "README.md is out of date: make readme")
    readme.write_text(new)
