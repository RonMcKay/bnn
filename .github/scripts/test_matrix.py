#!/usr/bin/env python3
"""Compute the GitHub Actions test matrix for bnn-pytorch.

The matrix is derived from two sources, so it never has to be edited by hand:

* ``pyproject.toml``: the lowest supported Python (``requires-python``) and the
  lowest supported torch (the ``torch>=X.Y`` dependency).
* PyPI: which torch minor releases exist and which CPython versions each one
  ships wheels for.
* uv: which CPython versions have a final release. torch often ships wheels
  for a Python that is still in alpha/beta; such a Python only gets a
  non-blocking job until it is released.

Scopes:

``corners``
    The two edges of the support window: oldest Python with the oldest torch,
    and newest Python with the newest torch. Runs on every PR and push.
``full``
    ``corners`` plus every torch minor on the oldest Python, every Python on
    the newest torch, and Windows on the newest versions. Runs on every PR
    once a maintainer enables auto-merge, weekly, on demand, and before every
    release.
``experimental``
    Early warnings that are allowed to fail: torch nightly, Pythons that torch
    supports but that are not released yet, and macOS (its hosted runners are
    often short on capacity, so a job may never start). Runs alongside every
    Compatibility run of ``full``, as a separate job, so it can never block a
    PR or a release.

Only the standard library and the ``uv`` executable are used, so the script
runs on any Python >= 3.11 without installing anything.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tomllib
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PYPI_URL = "https://pypi.org/pypi/torch/json"
LINUX = "ubuntu-latest"
# Required on the newest versions.
EXTRA_OSES = ("windows-latest",)
# Allowed to fail on the newest versions (scope "experimental").
EXPERIMENTAL_OSES = ("macos-latest",)

Version = tuple[int, int]


def parse_version(text: str) -> Version:
    major, minor = text.split(".")[:2]
    return int(major), int(minor)


def fmt(version: Version) -> str:
    return f"{version[0]}.{version[1]}"


def read_floors(pyproject: Path) -> tuple[Version, Version]:
    """Return (lowest Python, lowest torch) declared in pyproject.toml."""
    project = tomllib.loads(pyproject.read_text())["project"]

    python_match = re.fullmatch(r">=\s*(\d+\.\d+)", project["requires-python"])
    if not python_match:
        sys.exit(f"Unsupported requires-python: {project['requires-python']!r}")

    for requirement in project["dependencies"]:
        torch_match = re.fullmatch(r"torch\s*>=\s*(\d+\.\d+)(\.\d+)?", requirement)
        if torch_match:
            break
    else:
        sys.exit("pyproject.toml must declare a lower bound like 'torch>=2.1'")

    return parse_version(python_match[1]), parse_version(torch_match[1])


def torch_wheels() -> dict[Version, set[Version]]:
    """Map each torch minor release on PyPI to the CPython versions it supports.

    Support is read from the Linux x86_64 wheels of the latest patch release of
    each minor. Free-threaded (``cp313t``) wheels are ignored.
    """
    with urllib.request.urlopen(PYPI_URL, timeout=60) as response:
        releases = json.load(response)["releases"]

    latest_patch: dict[Version, tuple[int, int, int]] = {}
    for text, files in releases.items():
        if not re.fullmatch(r"\d+\.\d+\.\d+", text):
            continue  # skip pre-releases and local versions
        if not files or all(file.get("yanked") for file in files):
            continue
        version = tuple(int(part) for part in text.split("."))
        minor = version[:2]
        if version > latest_patch.get(minor, (0, 0, 0)):
            latest_patch[minor] = version

    wheel_tag = re.compile(r"-cp(\d)(\d+)-cp\1\2-.*manylinux.*x86_64\.whl$")
    support: dict[Version, set[Version]] = {}
    for minor, version in latest_patch.items():
        pythons = set()
        for file in releases[".".join(map(str, version))]:
            match = wheel_tag.search(file["filename"])
            if match and not file.get("yanked"):
                pythons.add((int(match[1]), int(match[2])))
        if pythons:
            support[minor] = pythons
    return support


def released_pythons() -> set[Version]:
    """CPython minors that uv can install as a final (not pre-release) build."""
    result = subprocess.run(
        ["uv", "python", "list", "--only-downloads", "--output-format", "json"],
        capture_output=True,
        text=True,
        check=True,
    )
    return {
        parse_version(item["version"])
        for item in json.loads(result.stdout)
        if item["implementation"] == "cpython"
        and re.fullmatch(r"\d+\.\d+\.\d+", item["version"])
    }


def entry(
    python: Version,
    torch: Version | str,
    os_name: str = LINUX,
    *,
    coverage: bool = False,
    experimental: bool = False,
    prerelease: bool = False,
) -> dict:
    torch_label = torch if isinstance(torch, str) else fmt(torch)
    os_label = os_name.removesuffix("-latest")
    python_label = fmt(python) + (" (pre-release)" if prerelease else "")
    return {
        "name": f"py{python_label} / torch {torch_label} / {os_label}",
        "python": fmt(python),
        "torch": torch_label,
        "os": os_name,
        "coverage": coverage,
        "experimental": experimental or prerelease,
    }


def build_matrix(
    scope: str,
    python_floor: Version,
    torch_floor: Version,
    support: dict[Version, set[Version]],
    released: set[Version],
) -> list[dict]:
    minors = sorted(minor for minor in support if minor >= torch_floor)
    if not minors or minors[0] != torch_floor:
        sys.exit(f"torch {fmt(torch_floor)} has no wheels on PyPI")

    def pythons_for(minor: Version) -> list[Version]:
        return sorted(p for p in support[minor] if p >= python_floor and p in released)

    if python_floor not in support[torch_floor]:
        sys.exit(
            f"torch {fmt(torch_floor)} has no wheels for Python {fmt(python_floor)};"
            " raise the torch floor or the Python floor in pyproject.toml"
        )

    newest_torch = minors[-1]
    newest_python = pythons_for(newest_torch)[-1]

    if scope == "experimental":
        # Pythons that torch already supports but that are not released yet.
        upcoming = sorted(p for p in support[newest_torch] if p > newest_python)
        entries = [entry(p, newest_torch, prerelease=True) for p in upcoming]
        # Operating systems whose runners may not be available.
        entries += [
            entry(newest_python, newest_torch, os, experimental=True)
            for os in EXPERIMENTAL_OSES
        ]
        # Upcoming torch releases.
        entries.append(entry(newest_python, "nightly", experimental=True))
        return entries

    entries = [
        entry(python_floor, torch_floor),
        entry(newest_python, newest_torch, coverage=True),
    ]
    if scope == "full":
        # Every torch minor, each on the oldest Python it supports.
        entries += [entry(pythons_for(minor)[0], minor) for minor in minors]
        # Every Python on the newest torch.
        entries += [entry(python, newest_torch) for python in pythons_for(newest_torch)]
        # Other operating systems only on the newest versions.
        entries += [entry(newest_python, newest_torch, os) for os in EXTRA_OSES]

    unique: dict[tuple, dict] = {}
    for item in entries:
        unique.setdefault((item["python"], item["torch"], item["os"]), item)
    return list(unique.values())


def summary(matrix: list[dict]) -> str:
    lines = [
        f"### Test matrix ({len(matrix)} jobs)",
        "",
        "| Python | torch | OS | Notes |",
        "| --- | --- | --- | --- |",
    ]
    for item in matrix:
        notes = []
        if item["coverage"]:
            notes.append("coverage upload")
        if item["experimental"]:
            notes.append("allowed to fail")
        cells = [item["python"], item["torch"], item["os"], ", ".join(notes)]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--scope", choices=("corners", "full", "experimental"), default="corners"
    )
    args = parser.parse_args()

    python_floor, torch_floor = read_floors(ROOT / "pyproject.toml")
    matrix = build_matrix(
        args.scope, python_floor, torch_floor, torch_wheels(), released_pythons()
    )

    print(summary(matrix))
    if output := os.environ.get("GITHUB_OUTPUT"):
        with open(output, "a") as handle:
            handle.write(f"matrix={json.dumps({'include': matrix})}\n")
    if step_summary := os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(step_summary, "a") as handle:
            handle.write(summary(matrix))


if __name__ == "__main__":
    main()
