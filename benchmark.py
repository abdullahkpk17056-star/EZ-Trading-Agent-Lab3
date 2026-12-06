"""Shared multi-metric benchmark and plot generation for the locked test set."""
import json
import numpy as np, pandas as pd, matplotlib.pyplot as plt, torch
from sklearn.metrics import RocCurveDisplay
from config import (PROCESSED_NPZ, MODEL_DIR, MODEL_MANIFEST, RESULTS, PLOTS, DEVICE)
from models import build_model, BUILDERS
from metrics import evaluate_model
from train import sha256_file


def load_model(name, input_shape, device):
    path=MODEL_DIR/f"{name.lower()}.pt"
    payload=torch.load(path,map_location=device,weights_only=True)
    model=build_model(name,input_shape).to(device); model.load_state_dict(payload["state_dict"]); model.eval()
    return model,path

def save_cm(matrix,name):
    fig,ax=plt.subplots(figsize=(4.4,3.8)); im=ax.imshow(matrix,cmap="Blues")
    ax.set_title(f"{name} - Held-out Test Confusion Matrix"); ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual"); ax.set_xticks([0,1],labels=["Down/Flat","Up"]); ax.set_yticks([0,1],labels=["Down/Flat","Up"])
    for (i,j),v in np.ndenumerate(matrix): ax.text(j,i,str(v),ha="center",va="center")
    fig.colorbar(im,ax=ax); fig.tight_layout(); fig.savefig(PLOTS/f"{name.lower()}_confusion_matrix.png",dpi=160); plt.close(fig)

def main():
    RESULTS.mkdir(parents=True,exist_ok=True); PLOTS.mkdir(parents=True,exist_ok=True)
    d=np.load(PROCESSED_NPZ); xtr,ytr=d["X_train"],d["y_train"]; xv,yv=d["X_validation"],d["y_validation"]; xt,yt=d["X_test"],d["y_test"]
    shape=tuple(xtr.shape[1:]); device=torch.device(DEVICE)
    manifest=json.loads(MODEL_MANIFEST.read_text(encoding="utf-8")); rows=[]; gaps=[]
    roc_fig,roc_ax=plt.subplots(figsize=(6.5,5.2)); train_fig,train_ax=plt.subplots(figsize=(7.4,4.6))
    for name in BUILDERS:
        model,path=load_model(name,shape,device)
        met_tr,*_=evaluate_model(model,xtr,ytr,device)
        met_val,*_=evaluate_model(model,xv,yv,device)
        met,truth,pred,prob,cm=evaluate_model(model,xt,yt,device,latency=True)
        save_cm(cm,name)
        row={"model":name,**{f"train_{k}":v for k,v in met_tr.items()},
             **{f"validation_{k}":v for k,v in met_val.items()},**{f"test_{k}":v for k,v in met.items()}}
        rows.append(row)
        gaps.append({"model":name,"train_accuracy":met_tr["accuracy"],"test_accuracy":met["accuracy"],
                     "accuracy_gap":met_tr["accuracy"]-met["accuracy"],
                     "false_positives":int(cm[0,1]),"false_negatives":int(cm[1,0])})
        if len(np.unique(truth))==2: RocCurveDisplay.from_predictions(truth,prob,name=name,ax=roc_ax)
        manifest["models"][name]["test_metrics"]=met
        manifest["models"][name]["sha256_verified_before_benchmark"]=(sha256_file(path)==manifest["models"][name]["sha256"])
        hist=pd.read_csv(RESULTS/"histories"/f"{name.lower()}_history.csv")
        train_ax.plot(hist.epoch,hist.train_loss,label=f"{name} train")
        train_ax.plot(hist.epoch,hist.validation_loss,linestyle="--",label=f"{name} val")
    result=pd.DataFrame(rows); gap=pd.DataFrame(gaps)
    result.to_csv(RESULTS/"benchmark_metrics.csv",index=False); gap.to_csv(RESULTS/"gap_analysis.csv",index=False)
    roc_ax.plot([0,1],[0,1],"k--",linewidth=1); roc_ax.set_title("ROC Curves - Held-out Test Set"); roc_ax.grid(alpha=.25); roc_ax.legend(); roc_fig.tight_layout(); roc_fig.savefig(PLOTS/"roc_curves.png",dpi=160); plt.close(roc_fig)
    metrics=["accuracy","precision","recall","f1","roc_auc","pr_auc"]
    fig,ax=plt.subplots(figsize=(9.5,5)); x=np.arange(len(metrics)); w=.19
    for i,(_,r) in enumerate(result.iterrows()): ax.bar(x+(i-1.5)*w,[r[f"test_{m}"] for m in metrics],w,label=r["model"])
    ax.set_xticks(x,metrics); ax.set_ylim(0,1); ax.set_ylabel("Score"); ax.set_title("Four Baseline Comparison - Test Metrics"); ax.legend(); ax.grid(axis="y",alpha=.25); fig.tight_layout(); fig.savefig(PLOTS/"test_metric_comparison.png",dpi=160); plt.close(fig)
    fig,ax=plt.subplots(figsize=(6.4,4)); ax.bar(gap.model,gap.accuracy_gap); ax.axhline(0,color="black",linewidth=.8); ax.set_ylabel("Train accuracy - test accuracy"); ax.set_title("Generalization Gap"); ax.grid(axis="y",alpha=.25); fig.tight_layout(); fig.savefig(PLOTS/"generalization_gap.png",dpi=160); plt.close(fig)
    train_ax.set_title("Training and Validation Loss"); train_ax.set_xlabel("Epoch"); train_ax.set_ylabel("BCE Loss"); train_ax.grid(alpha=.25); train_ax.legend(ncol=2,fontsize=7); train_fig.tight_layout(); train_fig.savefig(PLOTS/"training_curves.png",dpi=160); plt.close(train_fig)
    best=result.sort_values("test_f1",ascending=False).iloc[0]; worstgap=gap.sort_values("accuracy_gap",ascending=False).iloc[0]
    notes=["EZ Trading Agen - Gap and Failure Diagnosis", "===========================================",
           f"Best baseline by held-out test F1: {best.model} (F1={best.test_f1:.4f}).",
           f"Largest train-test accuracy gap: {worstgap.model} (gap={worstgap.accuracy_gap:.4f}).",
           "False positive: predicted UP while actual label was DOWN/FLAT.",
           "False negative: predicted DOWN/FLAT while actual label was UP.",
           "Interpret metrics jointly; class balance, ROC-AUC and confusion matrices matter.",
           "No trading profitability is claimed; fees, spread, slippage and portfolio risk are not modeled."]
    for _,r in gap.iterrows(): notes.append(f"{r.model}: FP={r.false_positives}, FN={r.false_negatives}, accuracy gap={r.accuracy_gap:.4f}.")
    (RESULTS/"failure_diagnosis.txt").write_text("\n".join(notes),encoding="utf-8")
    MODEL_MANIFEST.write_text(json.dumps(manifest,indent=2),encoding="utf-8")
    show=["model","test_accuracy","test_precision","test_recall","test_f1","test_roc_auc","test_pr_auc","test_latency_ms_per_sample"]
    print(result[show].to_string(index=False)); print(f"\nPlots saved to {PLOTS}")

if __name__=="__main__": main()
