"""Evaluate all four Lab 3 baselines and Lab 4 model on the identical locked test set."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd, torch, matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay, roc_curve, precision_recall_curve, auc
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT))
from models import build_model, BUILDERS
from src.proposed_model import build_proposed
from src.metrics import evaluate
FEATURES=["return_1d","return_5d","open_close_return","high_low_range","volume_change","sma_5_gap","sma_20_gap","volatility_10","rsi_14"]

def main():
    torch.set_num_threads(1)
    d=np.load(ROOT/"data/processed/prepared_data.npz"); xt,yt=d["X_test"],d["y_test"]
    rows=[]; predictions={}; probabilities={}; models={}
    base_manifest=json.loads((ROOT/"saved_models/baselines/manifest.json").read_text())
    for name in BUILDERS:
        m=build_model(name,tuple(xt.shape[1:])).cpu()
        payload=torch.load(ROOT/f"saved_models/baselines/{name.lower()}.pt",map_location="cpu",weights_only=True)
        m.load_state_dict(payload["state_dict"]); m.eval()
        met,pred,prob,cm=evaluate(m,xt,yt)
        params=sum(p.numel() for p in m.parameters())
        # Re-measure latency with the same evaluator and CPU protocol for every model.
        latency=met["latency_ms"]
        rows.append({"category":"Baseline","model":name,"parameters":params,"accuracy":met["accuracy"],
          "precision":met["precision"],"recall":met["recall"],"macro_f1":met["macro_f1"],
          "roc_auc":met["roc_auc"],"pr_auc":met["pr_auc"],"latency_ms":latency})
        predictions[name]=pred; probabilities[name]=prob; models[name]=m
    p=ROOT/"saved_models/proposed/best_model.pt"
    payload=torch.load(p,map_location="cpu",weights_only=True)
    m=build_proposed(9,payload.get("variant","full")).cpu(); m.load_state_dict(payload["state_dict"]); m.eval()
    met,pred,prob,cm=evaluate(m,xt,yt)
    rows.append({"category":"Proposed","model":"EZ-Hybrid Attention","parameters":sum(x.numel() for x in m.parameters()),
      "accuracy":met["accuracy"],"precision":met["precision"],"recall":met["recall"],
      "macro_f1":met["macro_f1"],"roc_auc":met["roc_auc"],"pr_auc":met["pr_auc"],"latency_ms":met["latency_ms"]})
    predictions["EZ-Hybrid Attention"]=pred; probabilities["EZ-Hybrid Attention"]=prob; models["EZ-Hybrid Attention"]=m
    out=pd.DataFrame(rows); out.to_csv(ROOT/"experiments/master_comparison.csv",index=False)
    # ROC and precision-recall curves
    fig,ax=plt.subplots(figsize=(7,5.5))
    for n,pr in probabilities.items():
        fpr,tpr,_=roc_curve(yt,pr); ax.plot(fpr,tpr,label=n)
    ax.plot([0,1],[0,1],"k--"); ax.set(xlabel="False Positive Rate",ylabel="True Positive Rate",title="ROC Curves — Locked Test Set"); ax.legend(); ax.grid(alpha=.25); fig.tight_layout()
    fig.savefig(ROOT/"results/plots/lab4_roc_curves.png",dpi=160); plt.close(fig)
    fig,ax=plt.subplots(figsize=(7,5.5))
    for n,pr in probabilities.items():
        prec,rec,_=precision_recall_curve(yt,pr); ax.plot(rec,prec,label=n)
    ax.set(xlabel="Recall",ylabel="Precision",title="Precision–Recall Curves — Locked Test Set"); ax.legend(); ax.grid(alpha=.25); fig.tight_layout()
    fig.savefig(ROOT/"results/plots/lab4_pr_curves.png",dpi=160); plt.close(fig)
    # Proposed confusion matrix
    ConfusionMatrixDisplay.from_predictions(yt,predictions["EZ-Hybrid Attention"],display_labels=["DOWN/FLAT","UP"],cmap="Blues")
    plt.title("EZ-Hybrid Attention — Locked Test Confusion Matrix"); plt.tight_layout()
    plt.savefig(ROOT/"results/plots/lab4_proposed_confusion_matrix.png",dpi=160); plt.close()
    # Five concrete misclassified test windows with sensitivity-based feature clues
    idx=pd.read_csv(ROOT/"data/processed/locked_test_indices.csv")
    scaler=np.load(ROOT/"data/processed/prepared_data.npz")
    x=torch.tensor(xt,dtype=torch.float32,requires_grad=True); m=models["EZ-Hybrid Attention"]
    failures=[]
    for i in np.where(predictions["EZ-Hybrid Attention"]!=yt)[0][:5]:
        m.zero_grad(set_to_none=True); xx=x[i:i+1].detach().clone().requires_grad_(True)
        logit=m(xx); torch.sigmoid(logit).sum().backward()
        attr=(xx.grad.abs()*xx.detach()).mean(dim=1)[0].numpy()
        top=np.argsort(attr)[::-1][:3]
        row=idx.iloc[i]
        failures.append({"test_index":int(i),"ticker":str(row.ticker),"feature_date":str(row.feature_date),
          "target_date":str(row.target_date),"actual":"UP" if yt[i] else "DOWN/FLAT",
          "predicted":"UP" if predictions["EZ-Hybrid Attention"][i] else "DOWN/FLAT",
          "probability_up":float(probabilities["EZ-Hybrid Attention"][i]),
          "top_sensitive_features":"; ".join(FEATURES[j] for j in top),
          "root_cause_note":"The model's strongest input sensitivities were "+", ".join(FEATURES[j] for j in top)+
             "; the direction was misclassified, indicating these signals were ambiguous or insufficient for this sample. This is a diagnostic hypothesis, not a proven causal explanation."})
    pd.DataFrame(failures).to_csv(ROOT/"experiments/five_failure_cases.csv",index=False)
    print(out.to_string(index=False)); print("\\nFive failure cases:",len(failures))
if __name__=="__main__": main()
