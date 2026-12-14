"""Four single-factor controlled variants: full, no attention, no multiscale, no focal loss."""
import sys, json, hashlib
from pathlib import Path
import numpy as np, pandas as pd, torch, matplotlib.pyplot as plt
from src.train_proposed import train_variant, ROOT, seed_all
from src.proposed_model import build_proposed
from src.metrics import evaluate

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    d=np.load(ROOT/"data/processed/prepared_data.npz"); xt,yt=d["X_test"],d["y_test"]
    variants=[("A_full","full","focal"),("B_without_attention","no_attention","focal"),
              ("C_without_multiscale","no_multiscale","focal"),("D_without_focal_loss","full","bce")]
    rows=[]; manifest={}
    for label,variant,loss in variants:
        print("\\n====",label,"====",flush=True)
        model,hist,be,bv=train_variant(variant,loss)
        if label=="A_full":
            path=ROOT/"saved_models/proposed/best_model.pt"
        else:
            path=ROOT/"saved_models/ablations"/(label.lower()+".pt")
        path.parent.mkdir(parents=True,exist_ok=True)
        torch.save({"model_name":label,"variant":variant,"loss":loss,"input_features":9,"state_dict":model.state_dict()},path)
        met,pred,prob,cm=evaluate(model,xt,yt)
        row={"variant":label,"component_removed":"none" if label=="A_full" else label.split("_",1)[1],
             "best_epoch":be,"best_validation_loss":bv,"parameters":sum(p.numel() for p in model.parameters()),**met}
        rows.append(row)
        hdir=ROOT/"results/lab4/histories"; hdir.mkdir(parents=True,exist_ok=True)
        pd.DataFrame(hist).to_csv(hdir/(label.lower()+"_history.csv"),index=False)
        manifest[label]={"weights":str(path.relative_to(ROOT)),"sha256":sha(path),"variant":variant,"loss":loss,"best_epoch":be}
    df=pd.DataFrame(rows); df.to_csv(ROOT/"experiments/lab4_ablation_table.csv",index=False)
    full=df.iloc[0]
    deltas=[]
    for _,r in df.iterrows():
        deltas.append({"variant":r.variant,"delta_accuracy":r.accuracy-full.accuracy,
                       "delta_macro_f1":r.macro_f1-full.macro_f1,"delta_roc_auc":r.roc_auc-full.roc_auc,
                       "delta_pr_auc":r.pr_auc-full.pr_auc,"delta_latency_ms":r.latency_ms-full.latency_ms})
    pd.DataFrame(deltas).to_csv(ROOT/"experiments/lab4_ablation_deltas.csv",index=False)
    (ROOT/"saved_models/ablations/manifest.json").write_text(json.dumps(manifest,indent=2))
    fig,ax=plt.subplots(figsize=(8,4.5)); dd=pd.DataFrame(deltas)
    x=np.arange(len(dd)); w=.2
    for i,k in enumerate(["delta_accuracy","delta_macro_f1","delta_roc_auc","delta_pr_auc"]):
        ax.bar(x+(i-1.5)*w,dd[k],w,label=k.replace("delta_","Δ "))
    ax.axhline(0,color="black",lw=.8); ax.set_xticks(x,dd.variant,rotation=15); ax.set_ylabel("Change from full model"); ax.legend(); ax.grid(axis="y",alpha=.25); fig.tight_layout()
    (ROOT/"results/plots").mkdir(exist_ok=True); fig.savefig(ROOT/"results/plots/lab4_ablation_delta.png",dpi=160); plt.close(fig)
    print(df.to_string(index=False)); print("\\nAblation results saved.")
if __name__=="__main__": main()
