"""Train the four baselines, save best validation weights and a SHA-256 manifest."""
import hashlib, json, random
from datetime import datetime, timezone
import numpy as np, pandas as pd, torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.utils.class_weight import compute_class_weight
from config import (PROCESSED_NPZ, MODEL_DIR, MODEL_MANIFEST, RESULTS, HISTORIES,
                    EPOCHS, BATCH_SIZE, LEARNING_RATE, PATIENCE, RANDOM_SEED, DEVICE)
from models import build_model, BUILDERS
from metrics import evaluate_model


def sha256_file(path):
    h=hashlib.sha256()
    with open(path,"rb") as f:
        for b in iter(lambda:f.read(1024*1024),b""): h.update(b)
    return h.hexdigest()

def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(1)

def main():
    seed_all(RANDOM_SEED); MODEL_DIR.mkdir(parents=True,exist_ok=True); HISTORIES.mkdir(parents=True,exist_ok=True)
    data=np.load(PROCESSED_NPZ)
    xtr,ytr=data["X_train"],data["y_train"]; xv,yv=data["X_validation"],data["y_validation"]
    input_shape=tuple(xtr.shape[1:]); device=torch.device(DEVICE)
    classes,counts=np.unique(ytr,return_counts=True)
    if len(classes)<2: raise ValueError("Training split has only one class; cannot fit binary classifier.")
    class_weights=compute_class_weight("balanced",classes=classes,y=ytr)
    pos_weight=float(class_weights[list(classes).index(1)]/class_weights[list(classes).index(0)])
    manifest={"project":"EZ Trading Agen","framework":f"PyTorch {torch.__version__}",
              "input_shape":list(input_shape),"decision_threshold":0.5,
              "training_device":str(device),"random_seed":RANDOM_SEED,
              "class_counts_train":{str(int(c)):int(n) for c,n in zip(classes,counts)},
              "models":{},"trained_at_utc":datetime.now(timezone.utc).isoformat()}

    train_ds=TensorDataset(torch.tensor(xtr,dtype=torch.float32),torch.tensor(ytr,dtype=torch.float32))
    train_loader=DataLoader(train_ds,batch_size=BATCH_SIZE,shuffle=True,drop_last=False)
    xv_t=torch.tensor(xv,dtype=torch.float32,device=device); yv_t=torch.tensor(yv,dtype=torch.float32,device=device)
    for name in BUILDERS:
        print(f"\n=== Training {name} ===")
        seed_all(RANDOM_SEED)
        model=build_model(name,input_shape).to(device)
        criterion=nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos_weight,dtype=torch.float32,device=device))
        optimizer=torch.optim.Adam(model.parameters(),lr=LEARNING_RATE,weight_decay=1e-5)
        scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer,mode="min",factor=0.5,patience=2,min_lr=1e-5)
        best_loss=float("inf"); best_epoch=0; wait=0; history=[]; best_state=None
        for epoch in range(1,EPOCHS+1):
            model.train(); train_losses=[]
            for xb,yb in train_loader:
                xb=xb.to(device); yb=yb.to(device)
                optimizer.zero_grad(set_to_none=True); logits=model(xb); loss=criterion(logits,yb)
                if not torch.isfinite(loss): raise RuntimeError(f"{name}: non-finite training loss at epoch {epoch}")
                loss.backward(); nn.utils.clip_grad_norm_(model.parameters(),max_norm=1.0); optimizer.step()
                train_losses.append(float(loss.detach().cpu()))
            model.eval()
            with torch.inference_mode(): val_loss=float(criterion(model(xv_t),yv_t).cpu())
            train_loss=float(np.mean(train_losses)); scheduler.step(val_loss)
            history.append({"epoch":epoch,"train_loss":train_loss,"validation_loss":val_loss,
                            "learning_rate":float(optimizer.param_groups[0]["lr"])})
            print(f"{name} epoch {epoch:02d}/{EPOCHS} train_loss={train_loss:.5f} val_loss={val_loss:.5f}")
            if val_loss < best_loss - 1e-5:
                best_loss=val_loss; best_epoch=epoch; wait=0
                best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
            else:
                wait+=1
            if wait>=PATIENCE:
                print(f"Early stopping at epoch {epoch}; best epoch={best_epoch}")
                break
        if best_state is None or not np.isfinite(best_loss): raise RuntimeError(f"{name}: no finite best checkpoint")
        model.load_state_dict(best_state); model.to(device); model.eval()
        weights_path=MODEL_DIR/f"{name.lower()}.pt"
        torch.save({"model_name":name,"input_shape":list(input_shape),"state_dict":model.state_dict()},weights_path)
        hist_path=HISTORIES/f"{name.lower()}_history.csv"; pd.DataFrame(history).to_csv(hist_path,index=False)
        val_metrics,*_=evaluate_model(model,xv,yv,device=device)
        manifest["models"][name]={"weights":str(weights_path.relative_to(MODEL_DIR.parents[1])),
            "sha256":sha256_file(weights_path),"status":"trained_and_saved",
            "best_epoch":int(best_epoch),"epochs_completed":int(len(history)),
            "first_train_loss":float(history[0]["train_loss"]),"last_train_loss":float(history[-1]["train_loss"]),
            "best_validation_loss":float(best_loss),"finite_loss_all_epochs":bool(np.isfinite([h["train_loss"] for h in history]+[h["validation_loss"] for h in history]).all()),
            "validation_metrics":val_metrics}
        print(f"Saved {weights_path}")
    MODEL_MANIFEST.write_text(json.dumps(manifest,indent=2),encoding="utf-8")
    print(f"\nModel manifest: {MODEL_MANIFEST}")

if __name__=="__main__": main()
