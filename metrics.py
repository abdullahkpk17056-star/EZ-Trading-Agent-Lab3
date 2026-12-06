"""Shared multi-metric evaluation for all four baselines."""
import time
import numpy as np
import torch
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, precision_score,
    recall_score, f1_score, roc_auc_score, average_precision_score, log_loss, confusion_matrix)

@torch.inference_mode()
def predict_probabilities(model, x, device="cpu", batch_size=512):
    model.eval(); outputs=[]
    for start in range(0, len(x), batch_size):
        xb = torch.as_tensor(x[start:start+batch_size], dtype=torch.float32, device=device)
        outputs.append(torch.sigmoid(model(xb)).detach().cpu().numpy())
    return np.concatenate(outputs).reshape(-1) if outputs else np.array([])

def inference_latency_ms(model, x, device="cpu", n=100):
    if len(x)==0: return float("nan")
    model.eval(); sample=torch.as_tensor(x[:1], dtype=torch.float32, device=device)
    with torch.inference_mode():
        for _ in range(10): model(sample)
        start=time.perf_counter()
        for i in range(min(n,len(x))): model(torch.as_tensor(x[i:i+1],dtype=torch.float32,device=device))
        elapsed=time.perf_counter()-start
    return 1000*elapsed/min(n,len(x))

def evaluate_model(model, x, y, device="cpu", latency=False):
    prob=predict_probabilities(model,x,device)
    pred=(prob>=0.5).astype(int); y=np.asarray(y).astype(int)
    out={"accuracy":float(accuracy_score(y,pred)),
         "balanced_accuracy":float(balanced_accuracy_score(y,pred)),
         "precision":float(precision_score(y,pred,zero_division=0)),
         "recall":float(recall_score(y,pred,zero_division=0)),
         "f1":float(f1_score(y,pred,zero_division=0)),
         "log_loss":float(log_loss(y,np.clip(prob,1e-7,1-1e-7),labels=[0,1]))}
    if len(np.unique(y))==2:
        out["roc_auc"]=float(roc_auc_score(y,prob)); out["pr_auc"]=float(average_precision_score(y,prob))
    else: out["roc_auc"]=float("nan"); out["pr_auc"]=float("nan")
    if latency: out["latency_ms_per_sample"]=float(inference_latency_ms(model,x,device))
    return out, y, pred, prob, confusion_matrix(y,pred,labels=[0,1])
