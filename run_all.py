"""
run_all.py  —  One-click pipeline runner.
Runs simulate → tinyml/train → tinyml/evaluate → figures/plot_all
in sequence with progress reporting.
"""
import subprocess, sys, time

steps = [
    ("Simulation (experiments 1–7)",  ["python", "simulate.py"]),
    ("TinyML training",               ["python", "tinyml/train.py"]),
    ("TinyML evaluation",             ["python", "tinyml/evaluate.py"]),
    ("Figure generation",             ["python", "figures/plot_all.py"]),
]

for title, cmd in steps:
    print(f"\n{'='*55}")
    print(f"  {title}")
    print(f"{'='*55}")
    t0 = time.time()
    result = subprocess.run(cmd, check=False)
    elapsed = time.time() - t0
    if result.returncode != 0:
        print(f"\nERROR in step '{title}'. Check output above.")
        sys.exit(1)
    print(f"\n  Done in {elapsed:.1f}s")

print("\n" + "="*55)
print("  All steps complete. Figures are in figures/")
print("="*55)
