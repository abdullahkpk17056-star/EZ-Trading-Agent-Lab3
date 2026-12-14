"""Run Lab 4 experiments and deployment checks; run from project root."""
import subprocess,sys
steps=[
 [sys.executable,"-m","src.ablation_study"],
 [sys.executable,"-m","src.compare_models"],
 [sys.executable,"-m","src.explainability"],
 [sys.executable,"-m","src.inference"],
 [sys.executable,"-m","src.verify_inference"],
]
for cmd in steps:
    print("\n>>> "," ".join(cmd),flush=True)
    subprocess.run(cmd,check=True)
print("\nLAB 4 PIPELINE: PASS (execution completed; see report for performance limitation)")
