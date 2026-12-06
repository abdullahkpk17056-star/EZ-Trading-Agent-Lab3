"""One-command pipeline. Default mode is synthetic smoke-test; use --real for Yahoo data."""
import argparse, os, subprocess, sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent

def run(script):
    print(f"\n>>> python {script}",flush=True)
    env=os.environ.copy()
    # Keep CPU BLAS/OpenMP thread counts modest for reproducible Colab/lab runs.
    env.setdefault("OMP_NUM_THREADS", "1")
    env.setdefault("MKL_NUM_THREADS", "1")
    env.setdefault("OPENBLAS_NUM_THREADS", "1")
    env.setdefault("NUMEXPR_NUM_THREADS", "1")
    subprocess.run([sys.executable,str(ROOT/script)],cwd=ROOT,check=True,env=env)

def main():
    p=argparse.ArgumentParser(); p.add_argument("--mode",choices=["synthetic","real"],default="synthetic"); args=p.parse_args()
    run("generate_demo_data.py" if args.mode=="synthetic" else "download_data.py")
    for script in ["prepare_data.py","train.py","benchmark.py","verify_reload.py"]: run(script)
    print("\nPIPELINE FINISHED. Review data_manifest.json and model manifest before reporting results.")
    if args.mode=="synthetic": print("WARNING: results are from synthetic_demo data and are NOT real-market findings.")
if __name__=="__main__": main()
