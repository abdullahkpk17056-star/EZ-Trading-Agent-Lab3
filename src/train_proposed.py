"""Train proposed model using Lab 3 locked train/validation arrays only."""
import os, sys, json, random, hashlib, argparse
from pathlib import Path
import numpy as np, pandas as pd, torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from src.proposed_model import build_proposed

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/"data/processed/prepared_data.npz"
OUT=ROOT/"saved_models/proposed"
HIST=ROOT/"results/lab4"
SEED=42; EPOCHS=10; BATCH=128; LR=0.001; PATIENCE=3

def seed_all():
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED); torch.set_num_threads(1)

def focal_loss(logits, targets, alpha=0.5, gamma=2.0):
    bce=nn.functional.binary_cross_entropy_with_logits(logits,targets,reduction="none")
    prob=torch.sigmoid(logits); pt=prob*targets+(1-prob)*(1-targets)
    at=alpha*targets+(1-alpha)*(1-targets)
    return (at*(1-pt).pow(gamma)*bce).mean()

def train_variant(variant, loss_kind="focal", epochs=EPOCHS):
    seed_all(); d=np.load(DATA)
    xtr,ytr=d["X_train"],d["y_train"]; xv,yv=d["X_validation"],d["y_validation"]
    model=build_proposed(xtr.shape[-1],variant).cpu()
    opt=torch.optim.Adam(model.parameters(),lr=LR,weight_decay=1e-5)
    scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(opt,mode="min",factor=.5,patience=2,min_lr=1e-5)
    ds=TensorDataset(torch.tensor(xtr,dtype=torch.float32),torch.tensor(ytr,dtype=torch.float32))
    loader=DataLoader(ds,batch_size=BATCH,shuffle=True, generator=torch.Generator().manual_seed(SEED))
    xv_t=torch.tensor(xv,dtype=torch.float32); yv_t=torch.tensor(yv,dtype=torch.float32)
    best=float("inf"); best_state=None; best_epoch=0; wait=0; hist=[]
    for ep in range(1,epochs+1):
        model.train(); losses=[]
        for xb,yb in loader:
            opt.zero_grad(set_to_none=True); logits=model(xb)
            loss=focal_loss(logits,yb) if loss_kind=="focal" else nn.functional.binary_cross_entropy_with_logits(logits,yb)
            loss.backward(); nn.utils.clip_grad_norm_(model.parameters(),1.0); opt.step()
            losses.append(loss.item())
        model.eval()
        with torch.no_grad():
            vl=focal_loss(model(xv_t),yv_t).item() if loss_kind=="focal" else nn.functional.binary_cross_entropy_with_logits(model(xv_t),yv_t).item()
        tl=float(np.mean(losses)); scheduler.step(vl)
        hist.append({"epoch":ep,"train_loss":tl,"validation_loss":vl,"learning_rate":opt.param_groups[0]["lr"]})
        print(f"{variant}/{loss_kind} epoch {ep}: train={tl:.5f} val={vl:.5f}",flush=True)
        if vl < best-1e-5:
            best=vl; best_epoch=ep; wait=0
            best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        else:
            wait+=1
            if wait>=PATIENCE: break
    model.load_state_dict(best_state); model.eval()
    return model, hist, best_epoch, best

if __name__=="__main__":
    ap=argparse.ArgumentParser(); ap.add_argument("--variant",default="full"); ap.add_argument("--loss",default="focal"); ap.add_argument("--epochs",type=int,default=EPOCHS); a=ap.parse_args()
    model,hist,be,bv=train_variant(a.variant,a.loss,a.epochs)
    name={"full":"full_proposed","no_attention":"without_attention","no_multiscale":"without_multiscale","bce":"without_focal_loss"}[a.variant if a.variant!="bce" else "full"]
    if a.variant=="bce": name="without_focal_loss"
    out=ROOT/"saved_models/ablations" if name!="full_proposed" else ROOT/"saved_models/proposed"
    out.mkdir(parents=True,exist_ok=True)
    path=out/("best_model.pt" if name=="full_proposed" else name+".pt")
    torch.save({"model_name":name,"variant":a.variant,"loss":a.loss,"input_features":9,"state_dict":model.state_dict()},path)
    hdir=ROOT/"results/lab4/histories"; hdir.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(hist).to_csv(hdir/(name+"_history.csv"),index=False)
    sha=hashlib.sha256(path.read_bytes()).hexdigest()
    print(json.dumps({"name":name,"weights":str(path.relative_to(ROOT)),"sha256":sha,"best_epoch":be,"best_validation_loss":bv,"parameters":sum(p.numel() for p in model.parameters())},indent=2))
