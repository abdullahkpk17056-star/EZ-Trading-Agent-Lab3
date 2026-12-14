"""Training-free predictor. Loads only the serialized model weights and saved scaler."""
import json, time
from pathlib import Path
import numpy as np
import torch
import joblib
from src.proposed_model import build_proposed

ROOT=Path(__file__).resolve().parents[1]
FEATURES=["return_1d","return_5d","open_close_return","high_low_range","volume_change","sma_5_gap","sma_20_gap","volatility_10","rsi_14"]

class ModelPredictor:
    def __init__(self, weights_path=None, preprocessor_path=None, device="cpu"):
        self.device=torch.device(device)
        self.weights_path=Path(weights_path) if weights_path else ROOT/"saved_models/proposed/best_model.pt"
        self.preprocessor_path=Path(preprocessor_path) if preprocessor_path else ROOT/"saved_models/preprocessors/feature_scaler.joblib"
        self.scaler=joblib.load(self.preprocessor_path)
        payload=torch.load(self.weights_path,map_location=self.device,weights_only=True)
        variant=payload.get("variant","full")
        self.model=build_proposed(input_features=int(payload.get("input_features",9)),variant=variant).to(self.device)
        self.model.load_state_dict(payload["state_dict"]); self.model.eval()

    def predict(self, raw_input):
        """raw_input: numeric (30,9) feature matrix in FEATURES order, before scaling."""
        arr=np.asarray(raw_input,dtype=np.float32)
        if arr.shape!=(30,9): raise ValueError(f"Expected raw_input shape (30,9), received {arr.shape}")
        if not np.isfinite(arr).all(): raise ValueError("raw_input contains NaN or infinite values")
        scaled=self.scaler.transform(arr).astype(np.float32)
        x=torch.tensor(scaled[None,:,:],dtype=torch.float32,device=self.device,requires_grad=True)
        t0=time.perf_counter()
        with torch.enable_grad():
            logits,attn=self.model(x,return_attention=True)
            prob=torch.sigmoid(logits)[0]
            self.model.zero_grad(set_to_none=True); prob.backward()
            grads=x.grad.detach().abs()[0]
            attribution=(grads*x.detach()[0]).abs().mean(dim=0).cpu().numpy()
        latency=(time.perf_counter()-t0)*1000
        p=float(prob.detach().cpu())
        top_features=np.argsort(attribution)[::-1][:3]
        top_times=np.argsort(attn.detach().cpu().numpy()[0])[::-1][:5]
        return {
            "prediction":"UP" if p>=0.5 else "DOWN/FLAT",
            "confidence":float(max(p,1-p)),
            "probability_up":p,
            "latency_ms":float(latency),
            "explanation":{
                "method":"temporal attention weights plus gradient-times-input feature attribution",
                "top_features":[{"feature":FEATURES[int(i)],"importance":float(attribution[i])} for i in top_features],
                "important_time_steps_zero_based":[int(i) for i in top_times],
                "note":"Attributions indicate model sensitivity, not causal financial explanations."
            }
        }

if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument("--input-json",default=str(ROOT/"deployment/unseen_raw_sample.json"))
    args=parser.parse_args()
    predictor=ModelPredictor()
    raw=np.asarray(json.loads(Path(args.input_json).read_text(encoding="utf-8")),dtype=np.float32)
    print(json.dumps(predictor.predict(raw),indent=2))
