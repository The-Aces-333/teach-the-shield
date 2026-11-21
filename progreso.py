"""Progress of an experiment batch, in plain language.

    python progreso.py                 # 'quick' batch
    python progreso.py --exp full
    python progreso.py --cada 60       # refreshes every 60 s (Ctrl+C to exit)
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import time
from pathlib import Path

NOMBRES = {
    "curriculum_tail":         "Curriculum   · full training wheels (tail)",
    "curriculum_immediate":    "Curriculum   · basic training wheels (immediate)",
    "curriculum_none":         "Curriculum   · no training wheels",
    "scratch_tail":            "From scratch · full training wheels (tail)",
    "scratch_immediate":       "From scratch · basic training wheels (immediate)",
    "scratch_none":            "From scratch · no training wheels",
    "curriculum_tail_1step":   "Curriculum   · tail · short horizon",
    "baseline_v0":             "Initial version (v0)",
    "curriculum_tail_starve1": "Curriculum   · tail · starvation n²",
    "curriculum_tail_starve4": "Curriculum   · tail · starvation 4n²",
    "curriculum_anneal":       "Curriculum   · withdrawing training wheels",
    "scratch_anneal":          "From scratch · withdrawing training wheels",
    "curriculum_anneal_slow":  "Curriculum   · withdrawing training wheels (slow)",
    "curriculum_tail_ppo":      "PPO · Curriculum · full training wheels (tail)",
    "curriculum_immediate_ppo": "PPO · Curriculum · basic training wheels (immediate)",
    "curriculum_none_ppo":      "PPO · Curriculum · no training wheels",
    "scratch_tail_ppo":         "PPO · From scratch · full training wheels (tail)",
    "scratch_immediate_ppo":    "PPO · From scratch · basic training wheels (immediate)",
    "scratch_none_ppo":         "PPO · From scratch · no training wheels",
    "curriculum_anneal_ppo":    "PPO · Curriculum · withdrawing training wheels",
    "repro_shield":             "Reproduction · always shielded",
    "repro_sudden":             "Reproduction · sudden switch-off",
    "repro_smooth":             "Reproduction · smooth switch-off",
    "repro_informed":           "Reproduction · informed shield",
    "repro_none":               "Reproduction · no shield",
    "repro_shield_ppo":         "PPO · Reproduction · always shielded",
    "repro_sudden_ppo":         "PPO · Reproduction · sudden switch-off",
    "repro_smooth_ppo":         "PPO · Reproduction · smooth switch-off",
    "repro_none_ppo":           "PPO · Reproduction · no shield",
}


def leer(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def estado_run(d: Path) -> dict:
    """State of a run folder: pending / running / finished + levels."""
    if not (d / "config.json").exists():
        return {"estado": "pendiente", "niveles": {}}
    niveles = {int(r["n"]): r for r in leer(d / "levels.csv")}
    evals = leer(d / "evals.csv")
    if (d / "DONE").exists():
        estado = "terminado"
    else:
        # if its log has not changed for > 5 min, the run was cut off (it will be repeated on relaunch)
        log = d / "log.txt"
        vivo = log.exists() and time.time() - log.stat().st_mtime < 300
        estado = "en curso" if vivo else "interrumpido"
    return {"estado": estado, "niveles": niveles, "ultima_eval": evals[-1] if evals else None, "dir": d}


# Compact cells: one letter per board size.
#   S = solved it   N = did not solve it (hit the limit)   … = training now
#   · = pending   ? = was cut off and will be repeated
def celda_curriculum(st: dict, ns: list[int]) -> str:
    if st["estado"] == "pendiente":
        return "·"
    if st["estado"] == "interrumpido":
        return "?"
    txt = "".join("S" if st["niveles"][n]["won"] == "1" else "N" for n in ns if n in st["niveles"])
    return txt + ("…" if st["estado"] == "en curso" else "")


def celda_scratch(sts: dict[int, dict]) -> str:
    out = ""
    for n, x in sorted(sts.items()):
        if x["estado"] == "terminado":
            lv = x["niveles"].get(n)
            out += "S" if lv and lv["won"] == "1" else "N"
        else:
            out += {"en curso": "…", "interrumpido": "?", "pendiente": "·"}[x["estado"]]
    return out


def ultima_linea_progreso(log: Path) -> str | None:
    if not log.exists():
        return None
    lineas = [l for l in log.read_text(encoding="utf-8", errors="replace").splitlines()
              if re.match(r"\s*\[n=\d+\] ep", l)]
    return lineas[-1].strip() if lineas else None


def informe(root: Path) -> str:
    man = json.loads((root / "manifest.json").read_text()) if (root / "manifest.json").exists() else {}
    configs = man.get("configs") or [p.name for p in sorted(root.iterdir()) if p.is_dir() and p.name != "paper"]
    s0, nseeds = man.get("seed0", 0), man.get("seeds", 3)
    ns = list(range(man.get("start_n", 10), man.get("end_n", 12) + 1))
    seeds = list(range(s0, s0 + nseeds))
    thr = man.get("threshold", 0.5)

    out = [f"Batch '{root.name}': boards {ns[0]}x{ns[0]} to {ns[-1]}x{ns[-1]}, {nseeds} repetitions (seeds).",
           f"Each letter is a size ({', '.join(f'{n}x{n}' for n in ns)}): S = solved it (won >= {thr:.0%} "
           "of 64 test games), N = hit the limit without solving it,",
           "… = training now, · = pending, ? = was cut off and will be repeated. "
           "'Curriculum' stops at the first N.",
           ""]
    ancho = max(len(NOMBRES.get(c, c)) for c in configs) + 2
    out.append("".ljust(ancho) + "".join(f"s{s}".ljust(6) for s in seeds) + "  (s = seed)")
    total = hechos = 0
    en_curso = []
    tabla_pasos = {}  # (config, n) -> list of steps until solved
    for cfg in configs:
        fila = NOMBRES.get(cfg, cfg).ljust(ancho)
        for s in seeds:
            if cfg.startswith("scratch"):
                sts = {n: estado_run(root / cfg / f"n{n}" / f"seed{s}") for n in ns}
                total += len(ns)
                hechos += sum(x["estado"] == "terminado" for x in sts.values())
                en_curso += [(cfg, s, x) for x in sts.values() if x["estado"] == "en curso"]
                for n, x in sts.items():
                    lv = x["niveles"].get(n)
                    if x["estado"] == "terminado" and lv and lv["won"] == "1":
                        tabla_pasos.setdefault((cfg, n), []).append(int(lv["env_steps"]))
                fila += celda_scratch(sts).ljust(6)
            else:
                st = estado_run(root / cfg / f"seed{s}")
                total += 1
                hechos += st["estado"] == "terminado"
                if st["estado"] == "en curso":
                    en_curso.append((cfg, s, st))
                for n, lv in st["niveles"].items():
                    if lv["won"] == "1":
                        tabla_pasos.setdefault((cfg, n), []).append(int(lv["env_steps"]))
                fila += celda_curriculum(st, ns).ljust(6)
        out.append(fila)

    out += ["", f"Finished training runs: {hechos} of {total}."]
    for cfg, s, st in en_curso:
        out += ["", f"NOW: {NOMBRES.get(cfg, cfg).strip()} · seed {s}  ({st['dir'].relative_to(root)})"]
        linea = ultima_linea_progreso(st["dir"] / "log.txt")
        if linea:
            m = re.search(r"\[n=(\d+)\].*?(?:steps|pasos)\s+(\d+).*?(?:mean fill|llenado medio)\(\d+\) ([\d.]+).*?(?:best|mejor) (\d+/\d+)\s+(\d+)s", linea)
            if m:
                n, pasos, llen, mejor, seg = m.groups()
                out.append(f"  board {n}x{n}: {int(pasos):,} training steps at this size, "
                           f"{int(seg) // 60} min. On average fills {float(llen):.0%} of the board; best game {mejor}.")
        ev = st.get("ultima_eval")
        if ev:
            out.append(f"  last test (64 games without exploring, board {ev['n']}x{ev['n']}): "
                       f"won {float(ev['win_rate']):.0%} (needs {thr:.0%}).")
        else:
            out.append("  no test yet: one is run when it wins a game during training.")
        out.append(f"  watch it play: .venv\\Scripts\\python play.py --model {st['dir'] / 'model_latest.pt'} --reload")

    if tabla_pasos:
        out += ["", "Training steps until each size is solved (mean over the seeds that solved it):"]
        out.append("".ljust(ancho) + "".join(f"{n}x{n}".ljust(16) for n in ns))
        for cfg in configs:
            fila = NOMBRES.get(cfg, cfg).ljust(ancho)
            for n in ns:
                v = tabla_pasos.get((cfg, n))
                fila += (f"{sum(v) / len(v) / 1e6:.2f} M ({len(v)})" if v else "-").ljust(16)
            out.append(fila)
        out.append("(M = millions of steps; in parentheses, how many seeds)")
    return "\n".join(out)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--exp", default="quick", help="name of the batch (folder in runs/exp/)")
    p.add_argument("--cada", type=float, default=0, help="refresh every N seconds")
    a = p.parse_args()
    root = Path("runs") / "exp" / a.exp
    if not root.exists():
        raise SystemExit(f"{root} does not exist")
    while True:
        txt = informe(root)
        if a.cada:
            os.system("cls" if os.name == "nt" else "clear")
            print(time.strftime("%H:%M:%S"), "\n")
        print(txt)
        if not a.cada:
            break
        time.sleep(a.cada)


if __name__ == "__main__":
    main()
