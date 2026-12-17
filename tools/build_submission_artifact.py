"""Build the deterministic analysis archive.

The archive includes ignored GPT/Gemini logs and judge-score caches, which
``git archive`` would omit.

Run:
  python tools/build_submission_artifact.py
"""
from __future__ import annotations

import argparse
import gzip
import io
import json
import platform
import subprocess
import tarfile
from importlib.metadata import version
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
ARCHIVE_ROOT = "conv-vs-ped-tutor-artifact"
DEFAULT_OUTPUT = Path("dist/conv-vs-ped-tutor-artifact.tar.gz")
TOP_LEVEL = (
    "LICENSE",
    "README.md",
    "CITATION.cff",
    "Dockerfile",
    ".dockerignore",
    ".github/workflows/ci.yml",
    "requirements.txt",
    "results/README.md",
    "tools/reproduce_inference.py",
    "supplement/study-design/paper-plan.md",
    "supplement/study-design/metric-amendment-2026-06-19.md",
    "supplement/study-design/cross-judge-amendment-2026-07-19.md",
    # Records the transport used for the released second-judge scores.
    "supplement/study-design/cross-judge-amendment-openrouter-2026-07-20.md",
    # Records pre-registration deviations and advisory diagnostics absent from raw logs.
    "supplement/study-design/decisions-log.md",
)
SOURCE_DIRS = ("agents", "analysis", "configs", "domain", "experiments", "protocol", "student", "supplement", "tools", "tests", "artifact")
RESULT_DIRS = (
    "results/confirmatory",
    "results/confirmatory_gpt",
    "results/confirmatory_gemini",
    "results/condition_adjusted_sensitivity",
    "results/ablation",
    "results/judge_robustness",
)
# All three transcript families are needed to reconstruct second-judge prompts
# (30 run directories each).
RAW_FAMILIES = {"sonnet": "conf-s0-*", "gpt": "conf-gpt-s0-*", "gemini": "conf-gemini-s0-*"}
# Local working files live in .local-archive/ and private/ directories at any depth.
EXCLUDED_PARTS = {"__pycache__", ".pytest_cache", ".local-archive", "private"}
EXCLUDED_NAMES = {".DS_Store"}


def acceptable(path: Path) -> bool:
    relative = path.relative_to(REPO_ROOT)
    return (
        path.is_file()
        and not path.is_symlink()
        # Include the figure scripts but not rendered figures.
        and not (relative.parts[:2] == ("analysis", "figures") and path.suffix != ".py")
        and not (set(relative.parts) & EXCLUDED_PARTS)
        and path.name not in EXCLUDED_NAMES
        # Unpromoted scoring attempts can contain ordinary filenames inside tmp.*.
        and not any(part.startswith("tmp.") for part in relative.parts)
    )


def public_sources() -> list[Path]:
    """Select versioned source files in a checkout, or every source file in an extracted archive."""
    if (REPO_ROOT / ".git").exists():
        output = subprocess.check_output(
            ["git", "-C", str(REPO_ROOT), "ls-files", "-z", "--", *SOURCE_DIRS]
        )
        candidates = [REPO_ROOT / n.decode("utf-8") for n in output.split(b"\0") if n]
    else:
        candidates = [p for directory in SOURCE_DIRS
                      for p in sorted((REPO_ROOT / directory).rglob("*"))]
    return [p for p in candidates if acceptable(p)]


def collect_payload() -> list[Path]:
    paths = {REPO_ROOT / name for name in TOP_LEVEL}
    paths.update(public_sources())
    for directory in RESULT_DIRS:
        root = REPO_ROOT / directory
        if root.is_dir():
            paths.update(p for p in root.rglob("*") if acceptable(p))

    raw_dirs = []
    for family, pattern in RAW_FAMILIES.items():
        family_dirs = sorted((REPO_ROOT / "logs").glob(pattern))
        if len(family_dirs) != 30:
            raise SystemExit(f"expected 30 {family} run directories, found {len(family_dirs)}")
        raw_dirs.extend(family_dirs)
    expected_names = {"calls.jsonl", "confirmatory_meta.json", "full_session_result.json"}
    for directory in raw_dirs:
        files = [p for p in directory.iterdir() if acceptable(p)]
        if {p.name for p in files} != expected_names:
            raise SystemExit(
                f"{directory.relative_to(REPO_ROOT)} does not contain exactly "
                f"{sorted(expected_names)}"
            )
        paths.update(files)
    n_expected = 30 * len(RAW_FAMILIES)
    if len(raw_dirs) != n_expected:
        raise SystemExit(f"expected {n_expected} confirmatory run directories, found {len(raw_dirs)}")

    missing = [p for p in paths if not p.is_file()]
    if missing:
        raise SystemExit(f"missing required payload files: {missing}")
    return sorted(paths, key=lambda p: str(p.relative_to(REPO_ROOT)))


def check_environment() -> None:
    pinned = json.loads((REPO_ROOT / "artifact/pinned-environment.json").read_text())
    failures = []
    if platform.python_version() != pinned["python"]:
        failures.append(f"python {platform.python_version()} != {pinned['python']}")
    for package, expected in pinned["packages"].items():
        observed = version(package)
        if observed != expected:
            failures.append(f"{package} {observed} != {expected}")
    if failures:
        raise SystemExit("pinned environment mismatch: " + "; ".join(failures))


def tar_info(relative: Path, size: int) -> tarfile.TarInfo:
    info = tarfile.TarInfo(f"{ARCHIVE_ROOT}/{relative.as_posix()}")
    info.size = size
    info.mtime = 0
    info.uid = info.gid = 0
    info.uname = info.gname = "root"
    info.mode = 0o644
    return info


def build(output: Path) -> None:
    check_environment()
    payload = collect_payload()

    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("wb") as raw:
        with gzip.GzipFile(filename="", mode="wb", fileobj=raw, compresslevel=9, mtime=0) as gz:
            with tarfile.open(fileobj=gz, mode="w", format=tarfile.PAX_FORMAT) as tar:
                for path in payload:
                    relative = path.relative_to(REPO_ROOT)
                    data = path.read_bytes()
                    tar.addfile(tar_info(relative, len(data)), io.BytesIO(data))

    n_raw_dirs = 30 * len(RAW_FAMILIES)
    try:
        shown = output.relative_to(REPO_ROOT)
    except ValueError:  # The output path can be outside the repository.
        shown = output
    print(f"wrote {shown} ({output.stat().st_size} bytes)")
    print(f"payload files {len(payload)}; raw run directories {n_raw_dirs}; "
          f"raw files {n_raw_dirs * 3}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    output = args.output if args.output.is_absolute() else REPO_ROOT / args.output
    build(output)


if __name__ == "__main__":
    main()
