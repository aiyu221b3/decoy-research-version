import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory


ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / "build"
RUN_ORDER = (3, 7, 1, 2, 4, 5, 6, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18)


def run(folder, module, *args):
    command = [sys.executable, "-B", "-m", module, *map(str, args)]
    print("+", " ".join(command), flush=True)
    subprocess.run(command, cwd=folder, check=True)


def prepare(folder, *, data=False, manuscript=False):
    for name in ("decoy", "experiments_new", "scripts", "tests"):
        shutil.copytree(ROOT / name, folder / name, ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copy2(ROOT / "pytest.ini", folder)
    if manuscript:
        for name in ("tables", "fonts"):
            shutil.copytree(ROOT / "manuscript" / name, folder / "manuscript" / name)
        for name in ("main.tex", "decoynat.bst", "references.bib", "supplement/frozen_checks.tex",
                     "figures/diagnostics/README.md", "figures/diagnostics/metrics.md"):
            target = folder / "manuscript" / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ROOT / "manuscript" / name, target)
    if data:
        skip = shutil.ignore_patterns("seed_*", "checkpoint_*", "_smoke*", "*.npy", "*.npz",
                                      "_logs", "pairs", "study_03_winregister_exact.json")
        shutil.copytree(ROOT / "results", folder / "results", ignore=skip)


def experiments(folder, workers, smoke=False):
    for index in RUN_ORDER:
        script, = (folder / "experiments_new").glob(f"new_{index:02}_*.py")
        run(folder, f"experiments_new.{script.stem}", "--workers", workers,
            *(["--smoke"] if smoke else []))
    run(folder, "experiments_new.c_budget", "--workers", workers,
        *(["--check"] if smoke else []))


def check(folder):
    run(folder, "pytest", "-q")
    for name in ("environment", "actions_counts_loops", "full_pipeline", "paper_claims"):
        run(folder, f"scripts.verify_{name}")
    run(folder, "scripts.analysis.verify_abstract_numbers")
    run(folder, "scripts.analysis.c_budget_stats")
    run(folder, "scripts.analysis.study_09_estimates", "--save-dir", "estimates")
    import pandas as pd
    for name in ("cells.csv", "estimates.csv"):
        original = folder / "results/deep_studies/study_09/tables" / name
        saved = pd.read_csv(original)
        actual = pd.read_csv(folder / "estimates" / name)
        pd.testing.assert_frame_equal(saved, actual, atol=1e-10, rtol=1e-10)
    print("Study 09 tables reproduced from 280,000 episode records.")


def figures(folder, paper=False):
    for module in ("make_paper_figures", "make_paper_fig00_overview"):
        run(folder, f"scripts.plots.{module}")
    images = folder / "manuscript/figures/paper/inter"
    if len(list(images.glob("paper_fig*.pdf"))) != 6:
        raise RuntimeError("Expected six figure PDFs")
    print("Figures:", images, flush=True)
    if paper:
        for name in ("main", "supplement/frozen_checks"):
            subprocess.run(["latexmk", "-pdf", "-halt-on-error", "-interaction=nonstopmode",
                            "-outdir=build", name + ".tex"], cwd=folder / "manuscript", check=True)
        print("PDFs:", folder / "manuscript/build", flush=True)


def gallery(folder):
    for module in ("gallery_part1_core_and_metagame", "gallery_part2_ablations_traces_and_stats",
                   "gallery_part3_extensions", "combine_gallery_pdf"):
        run(folder, f"scripts.plots.{module}")
    source = Path("manuscript/figures/diagnostics")
    images = folder / source
    text = (images / "README.md").read_text(encoding="utf-8")
    for suffix in ("png", "pdf"):
        paths = sorted(images.glob(f"fig*.{suffix}"))
        if len(paths) != 28 or any(not path.name.startswith(f"fig{i:02}_") or
                                   f"]({path.name})" not in text for i, path in enumerate(paths, 1)):
            raise RuntimeError(f"Expected 28 diagnostic {suffix} files matching the Markdown gallery")
    output = BUILD / "figures/diagnostics"
    shutil.copytree(images, output, dirs_exist_ok=True)
    print("Saved diagnostic figures in", output)


def studies(folder, workers):
    run(folder, "scripts.verify_all_12_runs")
    for index in range(1, 9):
        path, = (folder / "scripts/analysis").glob(f"study_{index:02}_*.py")
        run(folder, f"scripts.analysis.{path.stem}")
    run(folder, "scripts.analysis.replay_transfer", "--workers", workers)
    run(folder, "scripts.analysis.study_09_frozen_replay", "--workers", workers)
    run(folder, "scripts.analysis.study_09_estimates", "--save-dir", "results/deep_studies/study_09/tables")
    run(folder, "scripts.analysis.c_budget_stats", "--replay", "--workers", workers)
    run(folder, "scripts.analysis.c_budget_timing", "--workers", workers,
        "--out", "results/deep_studies/c_budget_support")
    run(folder, "scripts.analysis.verify_abstract_numbers", "--replay")
    check(folder)


def main():
    parser = argparse.ArgumentParser(description="Run Decoy experiments, checks and plots.")
    parser.add_argument("task", choices=["check", "smoke", "figures", "gallery", "paper", "train", "studies"])
    parser.add_argument("--workers", type=int, default=4, help="Experiment and replay worker count")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("Use at least one worker.")
    if sys.flags.optimize:
        parser.error("Run without -O or PYTHONOPTIMIZE so all checks are enabled.")
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[name] = "1"
    os.environ["MPLBACKEND"] = "Agg"
    os.environ.pop("PYTHONPATH", None)
    BUILD.mkdir(exist_ok=True)
    if args.task in ("smoke", "check", "figures", "gallery", "paper"):
        with TemporaryDirectory(dir=BUILD) as temp:
            folder = Path(temp)
            prepare(folder, data=args.task != "smoke", manuscript=args.task != "smoke")
            if args.task == "smoke":
                experiments(folder, args.workers, smoke=True)
            elif args.task == "check":
                check(folder)
            elif args.task == "gallery":
                gallery(folder)
            else:
                figures(folder, paper=args.task == "paper")
                output = BUILD / "figures"
                shutil.copytree(folder / "manuscript/figures/paper", output, dirs_exist_ok=True)
                print("Saved figures in", output)
                if args.task == "paper":
                    for name in ("main.pdf", "frozen_checks.pdf"):
                        shutil.copy2(folder / "manuscript/build" / name, BUILD / name)
                        print("Saved", BUILD / name)
    else:
        folder = BUILD / "training"
        if args.task == "train":
            if not folder.exists():
                folder.mkdir()
                prepare(folder, manuscript=True)
            else:
                print("Resuming the saved code and training state in", folder, flush=True)
            experiments(folder, args.workers)
        else:
            if not (folder / "results/new_runs/c_budget_100k/c_per_seed.csv").is_file():
                parser.error("Run the train step before studies.")
            studies(folder, args.workers)


if __name__ == "__main__":
    main()
