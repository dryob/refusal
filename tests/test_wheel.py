"""Check the rules shipped in a non-editable install, away from the checkout."""

import os
import shutil
import subprocess
import sys
from pathlib import Path
from zipfile import ZipFile

import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_wheel_includes_detection_rules(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("PIP_CONFIG_FILE", os.devnull)
    setuptools = pytest.importorskip("setuptools")
    pytest.importorskip("pip")
    try:
        setuptools.Distribution().get_command_class("bdist_wheel")
    except setuptools.errors.ModuleError:
        pytest.skip("bdist_wheel is unavailable offline")

    # Build from clean inputs so stale build or egg-info files cannot mask omissions.
    source = tmp_path / "source"
    shutil.copytree(ROOT / "refusal", source / "refusal")
    for name in ("pyproject.toml", "README.md", "LICENSE"):
        shutil.copy2(ROOT / name, source)

    pip = [sys.executable, "-m", "pip", "--disable-pip-version-check", "--no-cache-dir"]
    subprocess.run(
        [*pip, "wheel", "--no-index", "--no-deps", "--no-build-isolation", str(source)],
        cwd=tmp_path, check=True,
    )
    (wheel,) = tmp_path.glob("*.whl")
    rules = ROOT / "refusal" / "patterns"
    expected = {path.relative_to(ROOT).as_posix() for path in rules.glob("*.txt")}
    with ZipFile(wheel) as archive:
        assert expected <= set(archive.namelist())

    installed = tmp_path / "installed"
    subprocess.run(
        [*pip, "install", "--no-index", "--no-deps", "--target", str(installed), str(wheel)],
        cwd=tmp_path, check=True,
    )
    # Ignore PYTHONPATH and site-packages, including any editable install.
    subprocess.run(
        [sys.executable, "-E", "-S", "-c", "from refusal import patterns; assert patterns.COMPILED_DIRECT_REFUSAL"],
        cwd=installed, check=True,
    )
