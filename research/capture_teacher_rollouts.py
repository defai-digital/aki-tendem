"""Record target-generated coding continuations and aligned resident/target features."""
from pathlib import Path
import argparse, json, hashlib
import mlx.core as mx
from mlx_lm import load
from mlx_lm.generate import batch_generate
import numpy as np
parser = argparse.ArgumentParser(description=__doc__)
for key in ("prompts", "target", "small", "output"):
    parser.add_argument("--" + key, type=Path, required=True)
args = parser.parse_args()
target_path, small_path = args.target, args.small
target,tok=load(str(target_path));lm=target.language_model;small=load(str(small_path))[0].language_model
head=lm.model.embed_tokens.as_linear if lm.args.tie_word_embeddings else lm.lm_head
rows=list(map(json.loads,args.prompts.read_text().splitlines()))
out=args.output;out.mkdir(parents=True, exist_ok=True)
man={'fit':[],'cal':[]};generations=[]
for j in range(0,len(rows),6):
 pack=rows[j:j+6];inputs=[r['input_ids'] for r in pack]
 decoded=batch_generate(lm,tok,inputs,max_tokens=192,return_token_ids=True,verbose=False,prefill_batch_size=len(inputs),completion_batch_size=len(inputs),prefill_step_size=256)
 for r,p,gen in zip(pack,inputs,decoded.token_ids,strict=True):
    if len(gen)<2:continue
    ids=np.array(p+gen,dtype=np.int32);src=mx.array(ids[None,:]);hidden=lm.model(src)[0];x=small.model(src)[0];mx.eval(hidden,x)
    # Only the final prompt row and generated positions are eligible training features.
    start=len(p);anchors=np.arange(start,len(ids)-1)
    pred=np.concatenate([np.asarray(mx.argmax(head(hidden[v:v+min(32,len(ids)-1-v)]),axis=-1)) for v in range(start-1,len(ids)-1,32)])
    match=pred[:-1]==ids[anchors];labels=pred[1:]
    assert len(match)==len(anchors)==len(labels)
    name=r['id']+'.npz';sub=out/r['split'];sub.mkdir(exist_ok=True)
    np.savez(sub/name,tokens=ids,x=np.asarray(x[start:-1].astype(mx.float16)),h=np.asarray(hidden[start-1:-2].astype(mx.float16)),target=labels.astype(np.int32),anchor_match=match,anchor=ids[anchors])
    man[r['split']].append(dict(symbol=r['id'],anchor_start=start,source_sha256=r['source_sha256'],token_sha256=hashlib.sha256(ids.tobytes()).hexdigest(),rows=len(match),teacher_anchors=int(match.sum()),file=name))
    generations.append(dict(id=r['id'],split=r['split'],tokens=gen,canonical_next_matches=int(sum(labels==ids[anchors+1])),positions=len(anchors)))
 print('processed',j+len(pack),flush=True)
 for split,info in man.items():
    if info:(out/split/'manifest.json').write_text(json.dumps(info,indent=2)+'\n')
 (out/'sequences.jsonl').write_text(''.join(json.dumps(r,separators=(',',':'))+'\n' for r in generations))
