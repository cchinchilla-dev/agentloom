"""The release, CI and the Docker image build and install from uv.lock, with hashes."""

from __future__ import annotations

import re
import shlex
import tomllib
from pathlib import Path, PurePosixPath
from typing import Any

import yaml
from packaging.markers import Marker
from packaging.tags import Tag, compatible_tags, cpython_tags
from packaging.utils import parse_wheel_filename

_ROOT = Path(__file__).resolve().parents[2]
_WORKFLOWS = _ROOT / ".github" / "workflows"
# Either one lets a build skip the locked hashes while --require-hashes is still on the line
_UNCHECKED = frozenset({"--no-verify-hashes", "--no-build-isolation"})
_UNCHECKED_ENV = frozenset({"UV_NO_VERIFY_HASHES", "UV_NO_BUILD_ISOLATION"})
_PIP_SOURCES = frozenset(
    {"-i", "--index-url", "--extra-index-url", "-f", "--find-links", "--no-binary", "--no-index"}
)
# The runtime base the wheel test checks against: Debian trixie, glibc 2.41
_BASE_IMAGE = "python:3.14-slim"
_PYTHON = (3, 14)
_GLIBC_MINOR = 41
_INSTRUCTIONS = frozenset(
    {"FROM", "RUN", "COPY", "ADD", "WORKDIR", "ENV", "ARG", "USER", "ENTRYPOINT", "CMD"}
    | {"LABEL", "EXPOSE", "VOLUME", "SHELL", "HEALTHCHECK", "STOPSIGNAL", "ONBUILD"}
)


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


def _stages(dockerfile: str) -> dict[str, list[tuple[str, str]]]:
    """Each named stage's instructions as (keyword, arguments), continuation lines joined."""
    stages: dict[str, list[tuple[str, str]]] = {}
    current: list[tuple[str, str]] = []
    # Docker drops comment lines before joining continuations, even inside a RUN
    text = re.sub(r"(?m)^[ \t]*#.*\n", "", dockerfile)
    for raw in re.sub(r"\\\n", " ", text).splitlines():
        line = raw.strip()
        if not line:
            continue
        keyword, _, args = line.partition(" ")
        assert keyword.upper() in _INSTRUCTIONS, line
        if keyword.upper() == "FROM":
            match = re.search(r"\bAS\s+([\w-]+)\s*$", args, re.IGNORECASE)
            current = stages.setdefault(match.group(1) if match else "", [])
        current.append((keyword.upper(), args.strip()))
    return stages


def _run_commands(stage: list[tuple[str, str]]) -> list[list[str]]:
    """The commands of a stage's RUN instructions, split at ``&&`` and ``;``."""
    commands: list[list[str]] = []
    for keyword, args in stage:
        if keyword == "RUN":
            commands.append([])
            for token in shlex.split(args):
                if token in ("&&", ";"):
                    commands.append([])
                else:
                    commands[-1].append(token)
    return [argv for argv in commands if argv]


def _pip_subcommand(argv: list[str]) -> str | None:
    """The pip subcommand of ``pip``, ``pip3``, ``python -m pip`` or ``uv pip``, if any."""
    for i, token in enumerate(argv[:3]):
        if re.fullmatch(r"pip[\d.]*", token) and i + 1 < len(argv):
            return argv[i + 1]
    return None


def test_image_installs_locked_dependencies_with_hashes() -> None:
    """Both runtime images install the lock's wheels by hash, then the package without resolving."""
    stages = _stages((_ROOT / "Dockerfile").read_text(encoding="utf-8"))
    builder = _run_commands(stages["builder"])
    exports: dict[str, set[str]] = {}
    constraints: set[str] = set()
    for argv in (a for a in builder if a[:2] == ["uv", "export"]):
        assert "--locked" in argv and "--no-hashes" not in argv, argv
        out = _option(argv, "-o") or _option(argv, "--output-file")
        assert out, argv
        if _option(argv, "--only-group") == "build":
            constraints.add(out)
            continue
        assert "--no-dev" in argv and not {"--all-extras", "--all-groups"} & set(argv), argv
        assert not _option(argv, "--group"), argv
        exports[Path(out).name] = {argv[i + 1] for i, a in enumerate(argv) if a == "--extra"}
        copies = [a for k, a in stages["runtime-base"] if k == "COPY" and "--from=builder" in a]
        assert any(str(PurePosixPath(out).parent) in a for a in copies), (
            f"runtime-base does not copy {out}"
        )
    assert exports, "the builder exports no requirements from uv.lock"
    builds = [a for a in builder if a[:2] == ["uv", "build"]]
    assert builds, "the builder builds no wheel"
    for argv in builds:
        assert "--require-hashes" in argv and not _UNCHECKED & set(argv), argv
        assert _option(argv, "--build-constraints") in constraints, argv

    targets = {"production": {"observability"}, "production-lite": set()}
    for stage in ("builder", "runtime-base"):
        assert stages[stage][0][1].split()[0] == _BASE_IMAGE, stage
    # The last stage is what a bare docker build, and so the release, builds
    assert list(stages)[-1] == "production"
    runtime = {name for name, stage in stages.items() if stage[0][1].split()[0] == "runtime-base"}
    assert runtime == set(targets), runtime
    for target, extras in targets.items():
        commands = _run_commands(stages[target])
        installs = [i for i, a in enumerate(commands) if _pip_subcommand(a) == "install"]
        assert all(commands[i][0] == "pip" for i in installs), f"{target}: {commands}"
        assert len(installs) == 2, f"{target}: the pins, then the package alone: {commands}"
        for argv in (commands[i] for i in installs):
            assert "--no-deps" in argv, f"{target}: pip resolves from an index: {argv}"
            assert not _PIP_SOURCES & {a.split("=")[0] for a in argv}, f"{target}: {argv}"
            assert not any("[" in a for a in argv if not a.startswith("-")), f"{target}: {argv}"
        pinned = [i for i in installs if _option(commands[i], "-r")]
        assert len(pinned) == 1 and pinned[0] == installs[0], f"{target}: {commands}"
        argv = commands[pinned[0]]
        assert "--require-hashes" in argv and _option(argv, "--only-binary") == ":all:", argv
        requirements = Path(_option(argv, "-r") or "").name
        assert exports.get(requirements) == extras, f"{target} installs {requirements}"
        package = [a for a in commands[installs[1]][2:] if not a.startswith("-")]
        assert package == ["$WHEEL"], f"{target}: {commands[installs[1]]}"
        assert any("agentloom-*.whl" in a for a in commands[0]), f"{target}: {commands[0]}"
        checks = [i for i, a in enumerate(commands) if a[:2] == ["pip", "check"]]
        assert checks and checks[-1] > installs[-1], f"{target}: no pip check after the installs"


def _linux_tags(arch: str) -> set[Tag]:
    platforms = [f"manylinux_2_{minor}_{arch}" for minor in range(_GLIBC_MINOR, 4, -1)]
    platforms += [f"manylinux2014_{arch}", f"manylinux2010_{arch}", f"manylinux1_{arch}"]
    cp = f"cp{_PYTHON[0]}{_PYTHON[1]}"
    tags = set(cpython_tags(_PYTHON, abis=[cp], platforms=platforms))
    return tags | set(compatible_tags(_PYTHON, cp, platforms))


def test_locked_runtime_dependencies_have_linux_wheels() -> None:
    """The image installs --only-binary on both release platforms: every pin needs a wheel there."""
    packages: dict[str, list[dict[str, Any]]] = {}
    for package in _toml("uv.lock")["package"]:
        packages.setdefault(package["name"], []).append(package)
    root = packages["agentloom"][0]
    for arch in ("x86_64", "aarch64"):
        env = {"sys_platform": "linux", "platform_system": "Linux", "platform_machine": arch}
        version = ".".join(map(str, _PYTHON))
        env |= {"python_version": version, "python_full_version": f"{version}.0", "extra": ""}
        tags = _linux_tags(arch)
        todo = [*root["dependencies"], *root["optional-dependencies"]["observability"]]
        seen: set[tuple[str, str]] = set()
        while todo:
            dep = todo.pop()
            if "marker" in dep and not Marker(dep["marker"]).evaluate(env):
                continue
            [package] = [
                p for p in packages[dep["name"]] if dep.get("version", p["version"]) == p["version"]
            ]
            key = (package["name"], package["version"])
            todo += [d for e in dep.get("extra", []) for d in package["optional-dependencies"][e]]
            if key in seen:
                continue
            seen.add(key)
            todo += package.get("dependencies", [])
            wheels = [
                parse_wheel_filename(Path(w["url"]).name)[3] for w in package.get("wheels", [])
            ]
            assert any(t & tags for t in wheels), (
                f"{key} has no CPython 3.14 wheel for {arch} Linux"
            )
        assert len(seen) > 20, seen
