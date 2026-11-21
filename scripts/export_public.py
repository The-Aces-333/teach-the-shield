"""Copy the publishable part of this repository to a new folder, ready for a clean public repo.

Only files tracked by git are copied, minus internal material (reviews of the paper draft,
reading notes, slides, editor settings). Optionally also pack the raw results.

    python scripts/export_public.py ../snake-rl-public                 # code, paper, docs
    python scripts/export_public.py ../snake-rl-public --results       # + runs_logs.zip (CSV/JSON logs, ~300 MB raw)
    python scripts/export_public.py ../snake-rl-public --models        # + runs_models.zip (final networks, ~2.7 GB)

The zip files are meant for an archive such as Zenodo, not for git.
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]

# internal material that is not part of the public release
EXCLUDE_PREFIXES = (
    ".vscode/",
    "paper/reviews/",
    "paper/revision.md",
    "docs/correo_autores.md",
    "docs/lectura_carr_konighofer.md",
    "research_notes/",
    "reports/",
    "slides/",
)

# experiments used by the paper
PAPER_EXPERIMENTS = ("obstacle", "refuel", "repro", "robust", "duel", "ppofix", "rf_fresh")
LOG_SUFFIXES = (".csv", ".json", ".txt")


def tracked_files() -> list[str]:
    out = subprocess.run(["git", "ls-files"], cwd=REPO, capture_output=True, text=True, check=True)
    return [f for f in out.stdout.splitlines() if f]


def pack(dest: Path, name: str, keep) -> None:
    path = dest / name
    n = 0
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        for exp in PAPER_EXPERIMENTS:
            root = REPO / "runs" / "exp" / exp
            for f in sorted(root.rglob("*")):
                if f.is_file() and keep(f):
                    z.write(f, f.relative_to(REPO).as_posix())
                    n += 1
    print(f"{path}: {n} files, {path.stat().st_size / 1e6:.0f} MB")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dest", type=Path, help="target folder (must not exist or be empty)")
    ap.add_argument("--results", action="store_true", help="also write runs_logs.zip with the raw logs")
    ap.add_argument("--models", action="store_true", help="also write runs_models.zip with the final networks")
    a = ap.parse_args()

    dest = a.dest.resolve()
    if dest.exists() and any(dest.iterdir()):
        raise SystemExit(f"{dest} is not empty")
    if REPO in dest.parents or dest == REPO:
        raise SystemExit("the target folder must be outside this repository")
    dest.mkdir(parents=True, exist_ok=True)

    copied = skipped = 0
    for rel in tracked_files():
        if rel.startswith(EXCLUDE_PREFIXES):
            skipped += 1
            continue
        src = REPO / rel
        if not src.is_file():
            continue
        (dest / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dest / rel)
        copied += 1
    print(f"Copied {copied} files to {dest} ({skipped} internal files left out)")

    if a.results:
        pack(dest.parent, "runs_logs.zip", lambda f: f.suffix in LOG_SUFFIXES or f.name == "DONE")
    if a.models:
        pack(dest.parent, "runs_models.zip", lambda f: f.name == "model.pt" or (f.name.startswith("model_n") and f.suffix == ".pt"))


if __name__ == "__main__":
    main()
