'''SHAP GradientExplainer feature-attribution summary for the time-series classifier.'''
from pathlib import Path
import sys, json
import numpy as np, torch, matplotlib.pyplot as plt
import shap
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT))
from src.proposed_model import build_proposed
FEATURES=["return_1d","return_5d","open_close_return","high_low_range","volume_change","sma_5_gap","sma_20_gap","volatility_10","rsi_14"]
class ProbabilityModel(torch.nn.Module):
    def __init__(self,model): super().__init__(); self.model=model
    def forward(self,x): return torch.sigmoid(self.model(x)).unsqueeze(-1)
def main():
    torch.set_num_threads(1); d=np.load(ROOT/"data/processed/prepared_data.npz")
    xtr=torch.tensor(d["X_train"][:32],dtype=torch.float32); xt=torch.tensor(d["X_test"][:24],dtype=torch.float32)
    payload=torch.load(ROOT/"saved_models/proposed/best_model.pt",map_location="cpu",weights_only=True)
    model=build_proposed(9,payload.get("variant","full")); model.load_state_dict(payload["state_dict"]); model.eval()
    wrapped=ProbabilityModel(model).eval()
    explainer=shap.GradientExplainer(wrapped,xtr)
    vals=explainer.shap_values(xt,nsamples=40)
    if isinstance(vals,list): vals=vals[0]
    vals=np.asarray(vals)
    if vals.ndim==4: vals=vals[...,0]
    importance=np.mean(np.abs(vals),axis=(0,1))
    out=ROOT/"results/plots/lab4_shap_feature_importance.png"
    order=np.argsort(importance)
    fig,ax=plt.subplots(figsize=(8,5)); ax.barh([FEATURES[i] for i in order],importance[order])
    ax.set_xlabel("Mean absolute SHAP value"); ax.set_title("SHAP Feature Importance — Proposed Model")
    ax.grid(axis="x",alpha=.25); fig.tight_layout(); fig.savefig(out,dpi=170); plt.close(fig)
    (ROOT/"experiments/shap_feature_importance.json").write_text(json.dumps({FEATURES[i]:float(importance[i]) for i in np.argsort(importance)[::-1]},indent=2))
    print("SHAP plot:",out)
if __name__=="__main__": main()
