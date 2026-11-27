"""Authenticated acoustic embedding bundle loading for reference geometry."""
from __future__ import annotations
import hashlib,json,pickle
from pathlib import Path
import numpy as np
import pandas as pd

EMBEDDING_FILES=("config.json","sound_inventory.jsonl","pinyin_embeddings.pkl","reports/inference.json")
EXTRACTION={"layer":-1,"pooling":"mean_all","padding":"none","sample_rate":16000,"mono":True,"dtype":"float32"}
def sha256_file(path,chunk=1024*1024):
 h=hashlib.sha256()
 with Path(path).open("rb") as f:
  for data in iter(lambda:f.read(chunk),b""):h.update(data)
 return h.hexdigest()
def read_json(path):return json.loads(Path(path).read_text(encoding="utf-8"))
def read_jsonl(path):
 rows=[]
 with Path(path).open(encoding="utf-8") as f:
  for number,line in enumerate(f,1):
   if line.strip():
    try:rows.append(json.loads(line))
    except json.JSONDecodeError as exc:raise ValueError(f"Invalid JSONL {path}:{number}: {exc}") from exc
 return rows
def contained(root,relative):
 root=Path(root).resolve();path=(root/relative).resolve()
 if path!=root and root not in path.parents:raise ValueError(f"Artifact escapes bundle root: {relative!r}")
 return path
def verified_artifacts(root,manifest):
 artifacts=manifest.get("artifacts")
 if not isinstance(artifacts,dict) or not artifacts:raise ValueError(f"Missing artifacts map in {root}")
 verified={}
 for relative,want in sorted(artifacts.items()):
  path=contained(root,relative)
  if not path.is_file():raise FileNotFoundError(path)
  got=sha256_file(path)
  if got!=want:raise ValueError(f"SHA-256 mismatch for {path}: {got} != {want}")
  verified[relative]=got
 return verified
def comparable_model(value):
 if isinstance(value,str):return value
 if isinstance(value,dict):return {k:comparable_model(v) for k,v in value.items() if k!="backend"}
 if isinstance(value,list):return [comparable_model(v) for v in value]
 return value
def model_identifier(value):
 if isinstance(value,str):return value
 if isinstance(value,dict):
  for key in ("id","model_id","name","pretrained_model_name_or_path"):
   if isinstance(value.get(key),str):return value[key]
 return None
def load_embedding_bundle(name,root,expected_manifest_sha256,expected_model,expected_extraction=EXTRACTION):
 root=Path(root).resolve();mp=root/"manifest.json";manifest_bytes=mp.read_bytes();actual=hashlib.sha256(manifest_bytes).hexdigest()
 if actual!=expected_manifest_sha256:raise ValueError(f"Unexpected {name} manifest SHA-256: {actual}")
 manifest=json.loads(manifest_bytes)
 if manifest.get("bundle_type")!="acoustic_embeddings" or manifest.get("schema_version")!=1:raise ValueError(f"Unsupported embedding manifest contract for {name}")
 verified=verified_artifacts(root,manifest)
 for relative in EMBEDDING_FILES:
  if relative not in verified or not contained(root,relative).is_file():raise ValueError(f"Required verified embedding artifact is missing: {relative}")
 def read_pinned(relative):
  payload=contained(root,relative).read_bytes()
  if hashlib.sha256(payload).hexdigest()!=verified[relative]:raise ValueError(f"Embedding artifact changed while reading: {relative}")
  return payload
 config=json.loads(read_pinned("config.json"));inference=json.loads(read_pinned("reports/inference.json"));inventory=[json.loads(line) for line in read_pinned("sound_inventory.jsonl").splitlines() if line.strip()];labels=[x.get("label") for x in inventory]
 if any(not isinstance(x,str) or not x for x in labels) or len(labels)!=len(set(labels)):raise ValueError(f"Invalid or duplicate inventory labels for {name}")
 inventory_hash=verified["sound_inventory.jsonl"]
 if manifest.get("inventory_sha256")!=inventory_hash:raise ValueError(f"inventory_sha256 mismatch for {name}")
 if inference.get("errors",0)!=0:raise ValueError(f"Inference report contains errors for {name}")
 mm=manifest.get("model");cm=config.get("model")
 if comparable_model(mm)!=comparable_model(cm):raise ValueError(f"Manifest/config model mismatch for {name}")
 if model_identifier(mm)!=expected_model:raise ValueError(f"Unexpected model id for {name}")
 if not isinstance(mm,dict) or not isinstance(cm,dict):raise ValueError(f"Model configuration must be an object for {name}")
 for field,want in expected_extraction.items():
  if cm.get(field,mm.get(field))!=want:raise ValueError(f"Unexpected extraction setting {name}/{field}")
 raw=pickle.loads(read_pinned("pinyin_embeddings.pkl"))
 if not isinstance(raw,dict) or set(raw)!=set(labels):raise ValueError(f"Embedding labels do not exactly match inventory for {name}")
 vectors={};dims=set()
 for label in labels:
  v=np.asarray(raw[label])
  if v.ndim!=1 or not np.issubdtype(v.dtype,np.number):raise ValueError(f"Vector for {name}/{label} is not numeric 1-D")
  v=v.astype(np.float64,copy=False)
  if not np.isfinite(v).all() or np.linalg.norm(v)==0:raise ValueError(f"Vector for {name}/{label} is non-finite or zero")
  vectors[label]=v;dims.add(v.size)
 if len(dims)!=1:raise ValueError(f"Inconsistent dimensions for {name}")
 dimension=dims.pop()
 if manifest.get("count")!=len(vectors) or manifest.get("dimension")!=dimension:raise ValueError(f"Manifest count/dimension mismatch for {name}")
 return {"name":name,"root":root,"manifest":manifest,"config":config,"inference":inference,"inventory":inventory,"vectors":vectors,"manifest_sha256":actual,"artifact_sha256":verified,"inventory_sha256":inventory_hash,"dimension":dimension}
