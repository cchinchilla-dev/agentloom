"""The release and CI workflows build the packages from uv.lock, with hashes."""

from __future__ import annotations

import re
import shlex
import tomllib
from pathlib import Path
from typing import Any

import yaml

_ROOT = Path(__file__).resolve().parents[2]
_WORKFLOWS = _ROOT / ".github" / "workflows"
# Either one lets a build skip the locked hashes while --require-hashes is still on the line
_UNCHECKED = frozenset({"--no-verify-hashes", "--no-build-isolation"})
_UNCHECKED_ENV = frozenset({"UV_NO_VERIFY_HASHES", "UV_NO_BUILD_ISOLATION"})


def _workflow(name: str) -> dict[str, Any]:
    return yaml.safe_load((_WORKFLOWS / name).read_text(encoding="utf-8"))


def _toml(name: str) -> dict[str, Any]:
    return tomllib.loads((_ROOT / name).read_text(encoding="utf-8"))


def _name(requirement: str) -> str:
    match = re.match(r"[A-Za-z0-9._-]+", requirement)
    assert match, requirement
    return re.sub(r"[-_.]+", "-", match.group()).lower()


def _uv_commands(step: dict[str, Any]) -> list[list[str]]:
    """The uv command lines of a step; other lines may hold quotes that span several lines."""
    script = step.get("run", "").replace("\\\n", " ")
    return [shlex.split(line) for line in script.splitlines() if line.lstrip().startswith("uv ")]


def _option(argv: list[str], flag: str) -> str | None:
    for i, arg in enumerate(argv):
        if arg == flag and i + 1 < len(argv):
            return argv[i + 1]
        if arg.startswith(flag + "="):
            return arg.split("=", 1)[1]
    return None


def test_build_backend_is_in_the_lock() -> None:
    """Every package in build-system.requires is in the build group, locked with hashes."""
    pyproject = _toml("pyproject.toml")
    group = pyproject["dependency-groups"].get("build")
    assert group, "pyproject.toml has no build dependency group"
    requires = {_name(r) for r in pyproject["build-system"]["requires"]}
    assert requires <= {_name(r) for r in group}
    # uv sync --group dev must not install the build backend
    default_groups = pyproject.get("tool", {}).get("uv", {}).get("default-groups", ["dev"])
    assert default_groups != "all"
    assert "build" not in default_groups

    packages = {p["name"]: p for p in _toml("uv.lock")["package"]}
    locked_group = {d["name"] for d in packages["agentloom"]["dev-dependencies"].get("build", [])}
    assert requires <= locked_group, "uv.lock does not record the build group"
    for name in requires:
        artifacts = packages[name].get("wheels", []) + [packages[name].get("sdist", {})]
        assert all(a.get("hash", "").startswith("sha256:") for a in artifacts), name
    # 1.27 is the first hatchling that writes the SPDX license as License-Expression
    version = tuple(int(part) for part in packages["hatchling"]["version"].split(".")[:2])
    assert version >= (1, 27)


def test_package_builds_use_hashed_build_constraints() -> None:
    """Each uv build in a workflow takes its build backend from the lock, with hashes."""
    builds = 0
    for path in sorted(_WORKFLOWS.glob("*.yml")):
        workflow = _workflow(path.name)
        for job_id, job in workflow.get("jobs", {}).items():
            exported: set[str] = set()
            for step in job.get("steps", []):
                for argv in _uv_commands(step):
                    if argv[:2] == ["uv", "export"]:
                        assert "--locked" in argv, f"{path.name}:{job_id}: {argv}"
                        assert _option(argv, "--only-group") == "build", f"{path.name}:{job_id}"
                        out = _option(argv, "-o") or _option(argv, "--output-file")
                        assert out, f"{path.name}:{job_id}: {argv}"
                        exported.add(out)
                    elif argv[:2] == ["uv", "build"]:
                        builds += 1
                        assert "--require-hashes" in argv, f"{path.name}:{job_id}: {argv}"
                        assert not _UNCHECKED & set(argv), f"{path.name}:{job_id}: {argv}"
                        env = {*workflow.get("env", {}), *job.get("env", {}), *step.get("env", {})}
                        assert not _UNCHECKED_ENV & env, f"{path.name}:{job_id}: {env}"
                        assert _option(argv, "--build-constraints") in exported, (
                            f"{path.name}:{job_id}: the constraints are not exported from the lock"
                        )
    assert builds >= 2, "release.yml's build and ci.yml's package jobs both build"
    # --require-hashes checks what uv downloads, not what a restored cache holds
    release = _workflow("release.yml")["jobs"]["build"]["steps"]
    setup = [s for s in release if s.get("uses", "").startswith("astral-sh/setup-uv@")]
    assert [s["with"].get("enable-cache") for s in setup] == [False]


def test_release_uploads_dist_before_the_check() -> None:
    """dist/ is stored before check_dist.sh runs what it fetches from PyPI."""
    steps = _workflow("release.yml")["jobs"]["build"]["steps"]

    def index(predicate: Any) -> int:
        found = [i for i, step in enumerate(steps) if predicate(step)]
        assert len(found) == 1, found
        return found[0]

    build = index(lambda s: any(a[:2] == ["uv", "build"] for a in _uv_commands(s)))
    upload = index(lambda s: s.get("uses", "").startswith("actions/upload-artifact@"))
    check = index(lambda s: "scripts/check_dist.sh" in s.get("run", ""))
    assert build < upload < check
    upload_with = steps[upload]["with"]
    assert upload_with["name"] == "dist"
    assert upload_with["path"].rstrip("/") == "dist"
    assert upload_with.get("overwrite") is True, "a re-run of a failed check uploads dist again"


def test_setup_uv_pins_a_bundled_version() -> None:
    """Every setup-uv installs the newest uv whose checksum its pinned commit bundles."""
    found = 0
    for path in sorted(_WORKFLOWS.glob("*.yml")):
        for job_id, job in _workflow(path.name).get("jobs", {}).items():
            for step in job.get("steps", []):
                uses = step.get("uses", "")
                if not uses.startswith("astral-sh/setup-uv@"):
                    continue
                found += 1
                where = f"{path.name}:{job_id}"
                assert re.fullmatch(r"astral-sh/setup-uv@[0-9a-f]{40}", uses), where
                options = step.get("with", {})
                assert options.get("version") == "latest-known", where
                assert str(options.get("require-checksums")).lower() == "true", where
    assert found, "no setup-uv step found"
