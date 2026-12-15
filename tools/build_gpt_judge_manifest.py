"""Record checksums for the second judge's scores, caches and wire logs."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
ROBUSTNESS_DIR = REPO_ROOT / "results" / "judge_robustness"
DEFAULT_MANIFEST = REPO_ROOT / "artifact/manifests/gpt-judge-wire-log-manifest.sha256"
EXCLUDED_PARTS = {"__pycache__", ".pytest_cache"}
EXCLUDED_NAMES = {".DS_Store"}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _acceptable(p: Path) -> bool:
    relative = p.relative_to(REPO_ROOT)
    return (p.is_file() and not p.is_symlink()
            and not (set(relative.parts) & EXCLUDED_PARTS)
            and p.name not in EXCLUDED_NAMES
            # Exclude staging directories as well as temporary files.
            and not any(part.startswith("tmp.") for part in relative.parts))


def collect() -> list[Path]:
    if not ROBUSTNESS_DIR.is_dir():
        raise SystemExit(f"no {ROBUSTNESS_DIR.relative_to(REPO_ROOT)} -- run the cross-judge "
                         "audit first (analysis/run_cross_judge_audit.py).")
    return sorted((p for p in ROBUSTNESS_DIR.rglob("*") if _acceptable(p)),
                  key=lambda p: str(p.relative_to(REPO_ROOT)))


def _backends_in(obj) -> list[str]:
    """Collect judge backends from nested metadata."""
    found = []
    if isinstance(obj, dict):
        for key, value in obj.items():
            if key == "backend" and isinstance(value, (str, int, float)):
                found.append(str(value).strip().lower())
            else:
                found.extend(_backends_in(value))
    elif isinstance(obj, list):
        for item in obj:
            found.extend(_backends_in(item))
    return found


def refuse_mock_artifacts(files: list[Path]) -> None:
    """Reject synthetic scores before writing the release manifest."""
    offending = set()
    for p in files:
        # A truncated last record should not conceal earlier mock calls.
        found_mock = False
        try:
            if p.suffix == ".jsonl":
                with p.open(encoding="utf-8", errors="replace") as f:
                    for line in f:
                        if not line.strip():
                            continue
                        try:
                            rec = json.loads(line)
                        except Exception:  # noqa: BLE001 - skip the line, not the file
                            continue
                        if "mock" in _backends_in(rec):
                            found_mock = True
                            break
            elif p.suffix == ".json":
                found_mock = "mock" in _backends_in(json.loads(p.read_text(encoding="utf-8")))
        except Exception:  # noqa: BLE001 - unreadable file: nothing provable, still pinnable
            continue
        if found_mock:
            offending.add(_rel(p.parent))
    if offending:
        raise SystemExit(
            "Mock scores found in:\n  - " + "\n  - ".join(sorted(offending))
            + "\nRemove mock outputs before building the release manifest.")


def _rel(p: Path) -> str:
    try:
        return str(p.resolve().relative_to(REPO_ROOT.resolve()))
    except ValueError:
        return str(p)


def build(manifest: Path) -> None:
    files = collect()
    refuse_mock_artifacts(files)
    lines = [f"{_sha256(p)}  {p.relative_to(REPO_ROOT).as_posix()}" for p in files]
    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.write_text("\n".join(lines) + "\n")
    n_wire = sum(1 for p in files if p.parent.name == "wire")
    n_cache = sum(1 for p in files if p.parent.name == "cache")
    print(f"wrote {_rel(manifest)}  ({len(files)} files: "
          f"{n_wire} wire logs, {n_cache} score caches)")
    if n_wire == 0 and n_cache == 0:
        print("No wire logs or score caches found. Rebuild after scoring.")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    args = ap.parse_args()
    manifest = args.manifest if args.manifest.is_absolute() else REPO_ROOT / args.manifest
    build(manifest)


if __name__ == "__main__":
    main()
