"""Copy the publishable part of this repository to a new folder, ready for a clean public repo.

Only files tracked by git are copied, minus internal material (reviews of the paper draft,
reading notes, slides, editor settings). Optionally also pack the raw results.

    python scripts/export_public.py ../snake-rl-public                 # code, paper, docs
    python scripts/export_public.py ../snake-rl-public --results       # + runs_logs.zip (CSV/JSON logs, ~300 MB raw)
    python scripts/export_public.py ../snake-rl-public --models        # + runs_models.zip (final networks, ~2.7 GB)
    python scripts/export_public.py ../supplementary --anonymous --results  # anonymised code + logs: supplementary.zip

The zip files are meant for an archive such as Zenodo, not for git. With --anonymous the
author's name, e-mail, affiliation and repository URL are removed (for double-blind review),
the copy is checked for any of them, and the folder is packed into supplementary.zip.
"""
from __future__ import annotations

import argparse
import re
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


# --anonymous: replacements per file (exact text -> anonymous text) and strings that must not
# survive anywhere in the copy
ANON_REPLACE = {
    "LICENSE": [("Copyright (c) 2026 Jaime del Campo Montaña", "Copyright (c) 2026 Anonymous authors")],
    "README.md": [("  author  = {del Campo Monta{\\~n}a, Jaime},", "  author  = {Anonymous},"),
                  ("[doi:10.5281/zenodo.24638145](https://doi.org/10.5281/zenodo.24638145)",
                   "the record is withheld for review; the logs are included in this supplementary material")],
    "paper/main.tex": [
        ("\\author{\\name Jaime del Campo Montaña \\email jaime.del.campo.montana@gmail.com \\\\",
         "\\author{\\name Anonymous \\email anonymous@example.com \\\\"),
        ("      \\addr Universidad Carlos III de Madrid}", "      \\addr Anonymous institution}"),
        ("\\url{https://github.com/The-Aces-333/teach-the-shield}", "(withheld for review)"),
        ("\\url{https://doi.org/10.5281/zenodo.24638145}", "(withheld for review)"),
    ],
}
ANON_FORBIDDEN = ("jaime.del", "del campo", "montaña", "monta{\\~n}a", "aces-333", "teach-the-shield",
                  "24638145",
                  "carlos iii", "uc3m", "gmail")


def anonymise(dest: Path) -> None:
    for rel, subs in ANON_REPLACE.items():
        f = dest / rel
        text = f.read_text(encoding="utf-8")
        for old, new in subs:
            if old not in text:
                raise SystemExit(f"--anonymous: expected text not found in {rel}: {old!r}")
            text = text.replace(old, new)
        f.write_text(text, encoding="utf-8")
    leaks = []
    for f in dest.rglob("*"):
        if f.is_file():
            try:
                low = f.read_text(encoding="utf-8").lower()
            except UnicodeDecodeError:
                continue  # binary file (figures)
            leaks += [f"{f.relative_to(dest)}: {w}" for w in ANON_FORBIDDEN if w in low]
    if leaks:
        raise SystemExit("--anonymous: identifying text left:\n  " + "\n  ".join(leaks))
    print("Anonymised: no identifying text left")


def tracked_files() -> list[str]:
    out = subprocess.run(["git", "ls-files"], cwd=REPO, capture_output=True, text=True, check=True)
    return [f for f in out.stdout.splitlines() if f]


HOME_PATH = re.compile(r"[A-Za-z]:\\Users\\[^\\\s\"']+\\|/(?:home|Users)/[^/\s\"']+/")


def pack(dest: Path, name: str, keep, z: zipfile.ZipFile | None = None, scrub: bool = False) -> None:
    """write the paper's runs/exp files selected by keep into dest/name, or into the open zip z.
    scrub: replace home-folder paths (e.g. in tracebacks of log.txt) by <home>/ and refuse to
    write any file that still names the author"""
    path = dest / name
    n = 0
    own = z is None
    if own:
        z = zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED)
    for exp in PAPER_EXPERIMENTS:
        root = REPO / "runs" / "exp" / exp
        for f in sorted(root.rglob("*")):
            if not (f.is_file() and keep(f)):
                continue
            arc = f.relative_to(REPO).as_posix()
            if scrub:
                text = HOME_PATH.sub("<home>/", f.read_text(encoding="utf-8", errors="replace"))
                low = text.lower()
                bad = [w for w in ANON_FORBIDDEN if w in low]
                if bad:
                    raise SystemExit(f"--anonymous: {arc} names the author: {bad}")
                z.writestr(arc, text)
            else:
                z.write(f, arc)
            n += 1
    if own:
        z.close()
        print(f"{path}: {n} files, {path.stat().st_size / 1e6:.0f} MB")
    else:
        print(f"  + {n} log files")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dest", type=Path, help="target folder (must not exist or be empty)")
    ap.add_argument("--results", action="store_true", help="also write runs_logs.zip with the raw logs")
    ap.add_argument("--models", action="store_true", help="also write runs_models.zip with the final networks")
    ap.add_argument("--anonymous", action="store_true",
                    help="remove the author's identity and pack the copy into supplementary.zip")
    a = ap.parse_args()

    dest = a.dest.resolve()
    if dest.exists() and any(dest.iterdir()):
        raise SystemExit(f"{dest} is not empty")
    if REPO in dest.parents or dest == REPO:
        raise SystemExit("the target folder must be outside this repository")
    dest.mkdir(parents=True, exist_ok=True)

    copied = skipped = 0
    for rel in tracked_files():
        # this script names the author (in ANON_REPLACE), so it is not part of an anonymous copy
        if rel.startswith(EXCLUDE_PREFIXES) or (a.anonymous and rel == "scripts/export_public.py"):
            skipped += 1
            continue
        src = REPO / rel
        if not src.is_file():
            continue
        (dest / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dest / rel)
        copied += 1
    print(f"Copied {copied} files to {dest} ({skipped} internal files left out)")

    if a.anonymous:
        anonymise(dest)
        zpath = dest.parent / "supplementary.zip"
        with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
            for f in sorted(dest.rglob("*")):
                if f.is_file():
                    z.write(f, (Path("code") / f.relative_to(dest)).as_posix())
            if a.results:  # the raw logs go inside the supplementary zip, scrubbed
                pack(dest.parent, "", lambda f: f.suffix in LOG_SUFFIXES or f.name == "DONE", z=z, scrub=True)
        print(f"{zpath}: {zpath.stat().st_size / 1e6:.1f} MB")
        if a.models:
            raise SystemExit("--models is not packed in anonymous mode (too large for a supplementary file)")
        return

    if a.results:
        pack(dest.parent, "runs_logs.zip", lambda f: f.suffix in LOG_SUFFIXES or f.name == "DONE")
    if a.models:
        pack(dest.parent, "runs_models.zip", lambda f: f.name == "model.pt" or (f.name.startswith("model_n") and f.suffix == ".pt"))


if __name__ == "__main__":
    main()
