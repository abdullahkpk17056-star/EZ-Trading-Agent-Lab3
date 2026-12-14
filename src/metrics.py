"""Common multi-metric evaluator used for all five models."""
import time
import numpy as np
import torch
from sklearn.metrics import accuracy_score, balanced_accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, average_precision_score, log_loss, confusion_matrix

@torch.inference_mode()
def predict_probabilities(model, x, device="cpu", batch_size=512):
    model.eval(); out=[]
    for i in range(0,len(x),batch_size):
        xb=torch.as_tensor(x[i:i+batch_size],dtype=torch.float32,device=device)
        out.append(torch.sigmoid(model(xb)).cpu().numpy())
    return np.concatenate(out).reshape(-1) if out else np.array([])

def latency_ms(model, x, device="cpu", repeats=100):
    model.eval(); sample=torch.as_tensor(x[:1],dtype=torch.float32,device=device)
    with torch.inference_mode():
        for _ in range(10): model(sample)
        t=time.perf_counter()
        for _ in range(min(repeats,len(x))): model(sample)
    return (time.perf_counter()-t)*1000/min(repeats,len(x))

def evaluate(model,x,y,device="cpu"):
    p=predict_probabilities(model,x,device); pred=(p>=0.5).astype(int); y=np.asarray(y).astype(int)
    m={"accuracy":accuracy_score(y,pred),"balanced_accuracy":balanced_accuracy_score(y,pred),
       "precision":precision_score(y,pred,zero_division=0),"recall":recall_score(y,pred,zero_division=0),
       "macro_f1":f1_score(y,pred,average="macro",zero_division=0),
       "f1":f1_score(y,pred,zero_division=0),"log_loss":log_loss(y,np.clip(p,1e-7,1-1e-7),labels=[0,1]),
       "roc_auc":roc_auc_score(y,p),"pr_auc":average_precision_score(y,p),
       "latency_ms":latency_ms(model,x,device)}
    return m,pred,p,confusion_matrix(y,pred,labels=[0,1])
