"""Pack the LaTeX source of the preprint for arXiv (paper/arxiv_source.zip by default).

arXiv compiles the source itself, so the zip holds main.tex set to the preprint option, the
bibliography already processed (main.bbl), the TMLR style files and only the tables and
figures the paper uses. The script compiles the copy in a scratch folder first, so a zip that
would not build on arXiv is never written.

    python scripts/export_arxiv.py                  # -> paper/arxiv_source.zip
    python scripts/export_arxiv.py --out ../arxiv.zip
"""
from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import tempfile
import zipfile
from pathlib import Path

PAPER = Path(__file__).resolve().parents[1] / "paper"
STYLE = ("tmlr.sty", "tmlr.bst", "fancyhdr.sty", "refs.bib")


def used(tex: str) -> tuple[set[str], set[str]]:
    tables = set(re.findall(r"\\maybetable\{([^}]+)\}", tex)) | set(re.findall(r"\\input\{tables/([^}]+?)(?:\.tex)?\}", tex))
    figures = set(re.findall(r"\\maybefigure(?:\[[^]]*\])?\{([^}]+)\}", tex))
    # the macro definitions themselves read `#1` / `#2`
    return {t for t in tables if "#" not in t}, {f for f in figures if "#" not in f}


def run(cmd: list[str], cwd: Path) -> None:
    subprocess.run(cmd, cwd=cwd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=PAPER / "arxiv_source.zip")
    a = ap.parse_args()

    tex = (PAPER / "main.tex").read_text(encoding="utf-8")
    tables, figures = used(tex)
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        # arXiv runs plain `pdflatex main`: fix the preprint option inside the file
        (d / "main.tex").write_text("\\def\\tmlroption{preprint}\n" + tex, encoding="utf-8")
        for f in STYLE:
            shutil.copy2(PAPER / f, d / f)
        (d / "tables").mkdir()
        for t in sorted(tables):
            shutil.copy2(PAPER / "tables" / f"{t}.tex", d / "tables" / f"{t}.tex")
        (d / "figures").mkdir()
        for g in sorted(figures):
            shutil.copy2(PAPER / "figures" / f"{g}.pdf", d / "figures" / f"{g}.pdf")

        run(["pdflatex", "-interaction=nonstopmode", "main"], d)
        run(["bibtex", "main"], d)
        for _ in range(2):
            run(["pdflatex", "-interaction=nonstopmode", "main"], d)
        log = (d / "main.log").read_text(encoding="latin-1")
        if "Output written" not in log or re.search(r"undefined (references|citations)|Citation .* undefined", log):
            raise SystemExit("the arXiv copy does not compile cleanly; see main.log in a manual build")
        pages = re.search(r"Output written on main\.pdf \((\d+) pages", log).group(1)

        keep = ["main.tex", "main.bbl", *STYLE] + [f"tables/{t}.tex" for t in sorted(tables)] \
            + [f"figures/{g}.pdf" for g in sorted(figures)]
        with zipfile.ZipFile(a.out, "w", zipfile.ZIP_DEFLATED) as z:
            for f in keep:
                z.write(d / f, f)
    print(f"{a.out}: {len(keep)} files, {a.out.stat().st_size / 1e6:.1f} MB; test build: {pages} pages")


if __name__ == "__main__":
    main()
