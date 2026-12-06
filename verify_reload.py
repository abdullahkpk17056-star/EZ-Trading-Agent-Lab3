"""Rebuild architectures, verify saved-weight hashes, reload weights and predict."""
import json
from datetime import datetime, timezone
import numpy as np, torch
from config import PROCESSED_NPZ, MODEL_DIR, MODEL_MANIFEST, DEVICE
from models import build_model, BUILDERS
from train import sha256_file

def main():
    d=np.load(PROCESSED_NPZ); x=d["X_test"]; shape=tuple(d["X_train"].shape[1:]); device=torch.device(DEVICE)
    manifest=json.loads(MODEL_MANIFEST.read_text(encoding="utf-8")); records={}; all_ok=True
    for name in BUILDERS:
        path=MODEL_DIR/f"{name.lower()}.pt"; info=manifest.get("models",{}).get(name,{})
        if not path.exists() or not info.get("sha256"):
            records[name]={"status":"FAIL","reason":"weights_or_hash_missing"}; all_ok=False; print(name, "FAIL - missing weights/hash"); continue
        hash_ok=sha256_file(path)==info["sha256"]
        try:
            payload=torch.load(path,map_location=device,weights_only=True)
            model=build_model(name,shape).to(device); model.load_state_dict(payload["state_dict"]); model.eval()
            sample=torch.as_tensor(x[:5],dtype=torch.float32,device=device)
            with torch.inference_mode(): output=model(sample).detach().cpu().numpy()
            shape_ok=output.shape==(min(5,len(x)),); finite=bool(np.isfinite(output).all())
            ok=hash_ok and shape_ok and finite
            records[name]={"status":"PASS" if ok else "FAIL","sha256_match":bool(hash_ok),
                           "prediction_shape_valid":bool(shape_ok),"predictions_finite":finite,
                           "sample_count":int(len(output))}
        except Exception as exc:
            ok=False; records[name]={"status":"FAIL","reason":str(exc)}
        all_ok=all_ok and ok
        print(name, records[name]["status"], "- sha256, reload and finite prediction checks")
    manifest["reload_verification"]={"checked_at_utc":datetime.now(timezone.utc).isoformat(),
        "models":records,"overall_status":"PASS" if all_ok else "FAIL"}
    MODEL_MANIFEST.write_text(json.dumps(manifest,indent=2),encoding="utf-8")
    print("\nOVERALL:","PASS" if all_ok else "FAIL")
    if not all_ok: raise SystemExit(1)
if __name__=="__main__": main()
