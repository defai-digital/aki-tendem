"""Recapture prompt and generated teacher rows in a single causal forward."""
import argparse
from pathlib import Path
import hashlib
import json
import platform
import importlib.metadata as metadata
import numpy as np
import mlx.core as mx
from mlx_lm import load

parser = argparse.ArgumentParser(description=__doc__)
for key in ("target", "source", "output"):
    parser.add_argument("--" + key, type=Path, required=True)
args = parser.parse_args()
if args.output.resolve() == args.source.resolve():
    raise ValueError("Use a separate output folder")
lm = load(str(args.target))[0].language_model
head = lm.model.embed_tokens.as_linear if lm.args.tie_word_embeddings else lm.lm_head
ctx = args.output / "context"
ctx.mkdir(parents=True, exist_ok=True)
audit = []
def scores(h):
    return np.concatenate([np.asarray(mx.argmax(head(h[i:i+32]),axis=-1)) for i in range(0,len(h),32)])
def fingerprint(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()
for split in ("fit","cal"):
    src = args.source / split
    dest = args.output / split
    dest.mkdir(exist_ok=True)
    records=json.loads((src/"manifest.json").read_text())
    revised=[]
    for rec in records:
        with np.load(src/rec["file"]) as f:
            ids=f["tokens"]
            assert hashlib.sha256(ids.tobytes()).hexdigest()==rec["token_sha256"]
            start=rec["anchor_start"]
            def run(seq):
                return lm.model(mx.array(seq[None,:],mx.int32))[0]
            hidden=run(ids)
            argmax=scores(hidden[start-1:-1])
            low=np.asarray(hidden.astype(mx.float16))
            saved=low[start-1:-2]
            old=f["h"]
            now_match=argmax[:-1]==ids[start:-1]
            now_target=argmax[1:].astype(np.int32)
            assert len(old)==len(saved)==len(now_target) and np.isfinite(low).all()
            a,b=saved.astype(np.float32),old.astype(np.float32)
            norm=np.linalg.norm(a,axis=-1)*np.linalg.norm(b,axis=-1)
            cos=np.sum(a*b,axis=-1)/np.maximum(norm,1e-15)
            row=dict(task=rec["symbol"],n=len(saved),prefix=start-1,identical=int(np.all(saved==old,axis=-1).sum()),max_abs=float(np.max(abs(a-b))),cos_sum=float(cos.sum(dtype=np.float64)),min_cos=float(cos.min()),same_target=int(np.sum(now_target==f["target"])),same_anchor_flag=int(np.sum(now_match==f["anchor_match"])))
            if len(audit)<4:
                cut=start+min(6,len(ids)-start-1)
                altered=ids.copy()
                altered[cut:]=(altered[cut:]+317)%10000
                assert not np.array_equal(altered[cut:],ids[cut:])
                h2=np.asarray(run(altered)[:cut].astype(mx.float16))
                row["causal_prefix_rows"]=cut
                row["causal_prefix_identical"]=int(np.all(h2==low[:cut],axis=1).sum())
                row["causal_prefix_max_abs"]=float(np.max(abs(h2.astype(np.float32)-low[:cut].astype(np.float32))))
            np.save(ctx/(rec["symbol"]+".npy"),low[:start-1])
            np.savez(dest/rec["file"],tokens=ids,anchor=ids[start:-1],h=saved,target=now_target,anchor_match=now_match)
            revised.append(dict(rec,teacher_anchors=int(now_match.sum())))
            audit.append(row)
        if len(audit)%20==0: print("recaptured",len(audit),flush=True)
    (dest/"manifest.json").write_text(json.dumps(revised,indent=2)+"\n")
(ctx/"capture.json").write_text(json.dumps(audit)+"\n")
(args.output/"provenance.json").write_text(json.dumps(dict(machine=platform.node(),mlx=metadata.version("mlx"),mlx_lm=metadata.version("mlx-lm"),target_manifest_sha256=fingerprint(args.target/"axquant_manifest.json"),target_index_sha256=fingerprint(args.target/"model.safetensors.index.json"),source_manifests={k:fingerprint(args.source/k/"manifest.json") for k in ("fit","cal")},audit_sha256=fingerprint(ctx/"capture.json")),indent=2)+"\n")
