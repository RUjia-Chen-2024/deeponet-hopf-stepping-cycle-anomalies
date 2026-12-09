"""Redraw manuscript figures from archived plotting data."""
import argparse
import os
from pathlib import Path
import subprocess
import sys


def main():
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--figures", nargs="+", type=int, choices=range(1, 12),
                        help="default: Figures 1, 2 and 4–11; Figure 3 requires authorised inputs")
    parser.add_argument("--study-root", type=Path, help="complete local 5-ms analysis tree for Figure 3")
    parser.add_argument("--out", type=Path, default=here / "generated")
    args = parser.parse_args()
    numbers = args.figures or [1, 2, *range(4, 12)]
    env = {**os.environ, "HOPF_FIGURE_DIR": str(args.out.resolve()), "MPLBACKEND": "Agg"}
    if args.study_root:
        env["HOPF_STUDY_ROOT"] = str(args.study_root.resolve())
    if 3 in numbers:
        project = Path(env.get("HOPF_STUDY_ROOT", here.parent / "FOG_final_fit2s"))
        if not (project / "warning/results/case_Pt_33_FD33_4/paths.npz").is_file():
            parser.error("Figure 3 needs the local case export. See FIGURES.md.")
    args.out.mkdir(parents=True, exist_ok=True)
    for n in numbers:
        script = here / f"fig{n:02d}" / "draw.py"
        cmd = [sys.executable, "-B", str(script)]
        if n == 1:
            cmd.extend(["--simulate", "--draw"])
        subprocess.run(cmd, env=env, check=True)
    print(f"Rendered figures {numbers} to {args.out.resolve()}")


if __name__ == "__main__":
    main()
