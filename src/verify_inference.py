"""Verify deployment by calling only ModelPredictor with a held-out raw sample."""
import json
from pathlib import Path
from src.inference import ModelPredictor, ROOT
sample=json.loads((ROOT/"deployment/unseen_raw_sample.json").read_text(encoding="utf-8"))
result=ModelPredictor().predict(sample)
assert result["prediction"] in {"UP","DOWN/FLAT"}
assert 0.0 <= result["confidence"] <= 1.0
assert result["latency_ms"] >= 0
assert len(result["explanation"]["top_features"]) == 3
print(json.dumps({"status":"PASS","prediction":result["prediction"],"confidence":result["confidence"],
                  "latency_ms":result["latency_ms"],"explanation":result["explanation"]},indent=2))
