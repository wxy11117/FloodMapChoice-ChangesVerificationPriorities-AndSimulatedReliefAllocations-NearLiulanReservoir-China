"""Reproduce the manuscript tables, numerical checks and three study figures."""
import argparse
import json
import os
import sys
import hashlib
from pathlib import Path

from floodstudy.paths import ROOT, DATA


def draw_figures(destination, emf):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from floodstudy.plots import study_area, spatial_agreement, zone_allocation

    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":8,"svg.fonttype":"path",
                         "pdf.fonttype":42,"figure.facecolor":"white","savefig.facecolor":"white",
                         "axes.spines.top":False,"axes.spines.right":False})
    if emf and os.name != "nt":
        raise RuntimeError("Native EMF export needs Windows. SVG, PDF and PNG work on all platforms.")
    for name, module in (("figure_1_study_area",study_area),("figure_2_spatial_agreement",spatial_agreement),
                         ("figure_3_zone_allocation",zone_allocation)):
        fig = module.draw()
        try:
            for suffix in ("svg","pdf","png"):
                fig.savefig(destination/f"{name}.{suffix}",dpi=300)
            if emf:
                from floodstudy.plots.vector.outlined_emf import export_svg
                export_svg(destination/f"{name}.svg",destination/f"{name}.emf")
        finally:
            plt.close(fig)


def check_files():
    manifest = (ROOT/"MANIFEST.sha256").read_text(encoding="utf-8").splitlines()
    for line in manifest:
        expected, filename = line.split("  ",1)
        with (ROOT/filename).open("rb") as stream:
            actual = hashlib.file_digest(stream,"sha256").hexdigest()
        if actual != expected:
            raise ValueError(f"Checksum mismatch for {filename}")
    print(f"Verified {len(manifest)} file digests.")


def calculate(out, benchmark_dir, maps, echoes, decision_dir):
    from floodstudy import benchmark_results, map_results, decision_results
    summary = {
        "benchmark":benchmark_results.calculate(out,benchmark_dir),
        "maps":map_results.calculate(out,maps,echoes),
        "decisions":decision_results.calculate(out,decision_dir)
    }
    text = json.dumps(summary,indent=2,allow_nan=False)
    (out/"summary.json").write_text(text+"\n",encoding="utf-8")
    print("Tables 1-3 and numerical checks passed.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task",nargs="?",choices=["all","tables","figures","geodata","scenes","rebuild","verify"],default="all")
    parser.add_argument("--out",type=Path,default=ROOT/"results")
    parser.add_argument("--network-python",default=sys.executable,help="Interpreter with PyTorch for scenes or rebuild")
    parser.add_argument("--emf",action="store_true",help="Also export Windows Enhanced Metafiles")
    args = parser.parse_args()
    if not __debug__:
        parser.error("Use standard Python so numerical checks run.")
    if args.task == "verify":
        check_files()
        return
    if args.task in ("scenes", "rebuild"):
        required = [DATA/"inputs/scenes"/name for name in
                    ("afternoon_vv.tif", "evening_hh.tif", "evening_hv.tif")]
        if args.task == "rebuild":
            for line in (ROOT/"docs/benchmark.sha256").read_text(encoding="utf8").splitlines():
                required.append(DATA/"inputs/benchmark"/line.split("  ",1)[1])
        missing = [path for path in required if not path.is_file()]
        if missing:
            parser.error(f"{len(missing)} source files missing for {args.task}. "
                         "Use restore_inputs.py with your authorized copies (docs/DATA_SOURCES.md). "
                         "Run 'python reproduce.py geodata' with public files alone.")
    out = args.out.resolve()
    if out == ROOT or any(out.is_relative_to(ROOT/f) for f in ("data","weights","floodstudy")):
        parser.error("Choose a separate output directory")
    out.mkdir(parents=True,exist_ok=True)
    if args.task != "figures":
        benchmark_dir = DATA/"benchmark"
        maps, echoes, decision_dir = DATA/"spatial",DATA/"spatial/backscatter.csv",DATA/"decision"
        if args.task == "geodata":
            from floodstudy.rebuild import exposure_analysis
            decision_dir = exposure_analysis(out/"intermediate",maps)
        elif args.task in ("scenes","rebuild"):
            from floodstudy import rebuild
            work = out/"intermediate"
            maps,echoes,decision_dir = rebuild.study_area(work,args.network_python)
            if args.task == "rebuild":
                benchmark_dir = rebuild.benchmark(work,args.network_python)
        calculate(out,benchmark_dir,maps,echoes,decision_dir)
    if args.task != "tables":
        draw_figures(out,args.emf)
        print("Figures 1-3 exported.")
    print(out)


if __name__ == "__main__":
    main()
