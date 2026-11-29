"""Screen a merged low-rank FFN update on four self-fed fitted Qwen draft steps."""
import argparse
import hashlib
import json
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np

parser = argparse.ArgumentParser(description=__doc__)
for key in ("student", "embed", "head", "readout", "rollouts", "output"):
    parser.add_argument("--" + key, type=Path, required=True)
parser.add_argument("--warm", type=int, default=12)
parser.add_argument("--anchors", type=int, default=16)
args = parser.parse_args()
assert args.warm >= 1 and args.anchors >= 1
dtype = mx.bfloat16
eps = 1e-6
layer = "layers.0."
attn = layer + "self_attn."
mlp = layer + "mlp."
down_key = mlp + "down_proj"

def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()

def qmv(x, w, bits=4):
    return mx.quantized_matmul(x, w[0], scales=w[1], biases=w[2], group_size=64, bits=bits)

def triple(d):
    return tuple(d[k] for k in ("weight", "scales", "biases"))

def packed(w):
    return mx.quantize(w.astype(dtype), group_size=64, bits=4)

def dense(w, bits):
    return mx.dequantize(*w, group_size=64, bits=bits)

student_file = args.student / "ax-draft.safetensors"
manifest = json.loads((args.student / "ax-draft.json").read_text())
assert digest(student_file) == manifest["student_sha256"]
raw = mx.load(str(student_file))
projections, norms = {}, {}
for name, value in raw.items():
    key = name.removeprefix("mtp.").removesuffix(".weight")
    if value.ndim == 2:
        projections[key] = packed(value)
    else:
        norms[key] = (value.astype(mx.float32) + 1).astype(dtype)
original = raw["mtp." + down_key + ".weight"]
assert original.shape == (5120, manifest["inner_size"])
embed = mx.load(str(args.embed))
embed_ids = np.asarray(embed["ids"])
vocab = json.loads(args.readout.read_text())
output_ids = np.asarray(vocab["tokens"], np.int32)
head8 = triple(mx.load(str(args.head)))
assert len(output_ids) == len(head8[0]) == len(vocab["bias"])
head = mx.quantize(dense(head8, 8).astype(dtype), group_size=64, bits=3)
bias = mx.array(vocab["bias"], mx.float32)
id_map = np.full(max(int(embed_ids.max()), int(output_ids.max())) + 1, -1, dtype=np.int32)
id_map[embed_ids] = np.arange(len(embed_ids))
assert (id_map[output_ids] >= 0).all() and np.all(np.diff(embed_ids) > 0)
id_map = mx.array(id_map)
vocab_ids = mx.array(output_ids)
bank = triple(embed)
gamma = norms["norm"].astype(mx.float32)
assert float(mx.min(mx.abs(gamma)).item()) > 1e-6
rank = 64
rng = np.random.default_rng(12071)
sketch = mx.array(rng.normal(0, 1 / np.sqrt(original.shape[1]), (original.shape[1], rank)).astype(np.float32))
mx.eval(head, projections, norms)

def norm(h, key):
    return mx.fast.rms_norm(h, norms[key], eps)

def project(h, ids):
    indices = id_map[ids].reshape(-1)
    emb = dense(tuple(x[indices] for x in bank), 8).reshape(*ids.shape, 5120)
    x = qmv(mx.concatenate([norm(emb, "pre_fc_norm_embedding"), norm(h, "pre_fc_norm_hidden")], axis=-1), projections["fc"])
    z = norm(x, layer + "input_layernorm")
    return x, z

def kv(z, offset):
    batch, length, _ = z.shape
    k = qmv(z, projections[attn + "k_proj"]).reshape(batch, length, 4, 256)
    v = qmv(z, projections[attn + "v_proj"]).reshape(batch, length, 4, 256)
    return rope(norm(k, attn + "k_norm").transpose(0, 2, 1, 3), offset), v.transpose(0, 2, 1, 3)

def rope(x, offset):
    return mx.fast.rope(x, 64, traditional=False, base=10000000., scale=1., offset=offset)

def step(h, ids, offset, cache):
    x, z = project(h, ids)
    k, v = kv(z, offset)
    k, v = (mx.concatenate([a, b], axis=2) for a, b in zip(cache, (k, v)))
    qg = qmv(z, projections[attn + "q_proj"]).reshape(len(ids), 1, 24, 512)
    q, gate = mx.split(qg, 2, axis=-1)
    q = rope(norm(q, attn + "q_norm").transpose(0, 2, 1, 3), offset)
    a = mx.fast.scaled_dot_product_attention(q, k, v, scale=256**-.5).transpose(0, 2, 1, 3).reshape(len(ids), 1, -1)
    x = x + qmv(a * mx.sigmoid(gate.reshape(a.shape)), projections[attn + "o_proj"])
    z = norm(x, layer + "post_attention_layernorm")
    activation = nn.silu(qmv(z, projections[mlp + "gate_proj"])) * qmv(z, projections[mlp + "up_proj"])
    pre = x + qmv(activation, projections[down_key])
    hidden = norm(pre, "norm")
    pred = vocab_ids[mx.argmax(qmv(hidden, head, 3).astype(mx.float32) + bias, axis=-1)]
    return hidden, pred, (k, v), activation, pre

splits = json.loads((args.student / "results.json").read_text())
tasks = {}
candidates = {}
for directory in ("fit", "cal"):
    folder = args.rollouts / directory
    for item in json.loads((folder / "manifest.json").read_text()):
        name = item["symbol"]
        with np.load(folder / item["file"]) as s:
            ts, h = s["tokens"], s["h"]
            start = item["anchor_start"]
            ids = ts[start:]
            assert name not in tasks and np.array_equal(s["anchor"], ids[:-1])
            assert np.all(np.isin(ids, embed_ids))
            eligible = [i for i in range(args.warm, len(h)-4) if s["anchor_match"][i]
                        and np.array_equal(s["target"][i:i+4], ids[i+1:i+5])
                        and not np.isin(ids[i:i+5], [248044, 248046]).any()]
            if eligible:
                positions = np.linspace(0, len(eligible)-1, min(args.anchors,len(eligible)), dtype=int)
                candidates[name] = [eligible[j] for j in positions]
                tasks[name] = (start, ids, h)
train, dev, held = [[k for k in splits[group] if k in tasks] for group in ("fit","selection","held")]
assert train and dev and held and len(set(train+dev+held)) == len(train+dev+held)
def evaluate(keys, collect=False):
    samples = [(name,i) for name in keys for i in candidates[name]]
    counts = {k:[] for k in keys}
    hit = np.zeros(4, np.int64)
    captured = []
    for ib in range(0,len(samples),12):
        chunk = samples[ib:ib+12]
        source = [tasks[name] for name,_ in chunk]
        ix = [i for _,i in chunk]
        def gather(arr,first,last):
            return np.stack([s[arr][i+first:i+last] for s,i in zip(source,ix)])
        off = mx.array([s[0]+i for s,i in zip(source,ix)], mx.int32)
        _, z = project(mx.array(gather(2,-args.warm,0)).astype(dtype), mx.array(gather(1,-args.warm,0)))
        # The MTP entry for token at target position n uses predecessor n-1.
        cache = kv(z, off-args.warm)
        hidden = mx.array(gather(2,0,1)).astype(dtype)
        ids = mx.array(gather(1,0,1))
        alive = np.ones(len(ix),bool)
        length = np.zeros(len(ix),int)
        for j in range(4):
            hidden, ids, cache, act, pre = step(hidden,ids,off+j,cache)
            if collect:
                # h[i] is the row preceding anchor i. h[i+j+1] scores the next target token.
                goal = mx.array(gather(2,j+1,j+2)).astype(mx.float32)/gamma
                y = mx.fast.rms_norm(goal,None,eps)*mx.sqrt(mx.mean(pre.astype(mx.float32)**2,axis=-1,keepdims=True)+eps)-pre.astype(mx.float32)
                a = act.reshape(len(ix),-1).astype(mx.float32)@sketch
                captured.append((j,np.asarray(a)[alive],np.asarray(y[:,0,:])[alive]))
            correct = np.asarray(ids)[:,0] == gather(1,j+1,j+2)[:,0]
            alive &= correct
            hit[j] += alive.sum()
            length += alive
        for (k,_),n in zip(chunk,length):
            counts[k].append(int(n))
    per = {k:float(np.mean(v)) for k,v in counts.items()}
    return dict(anchors=len(samples),prefix_hits=hit.tolist(),mean_prefix=float(np.mean(list(per.values()))),per_task=per),captured

def install(delta,scale):
    merged = (original.astype(mx.float32)+scale*delta).astype(dtype)
    projections[down_key] = packed(merged)
    mx.eval(projections[down_key])
    return merged

def fit(rows,shuffled):
    A=[];Y=[]
    for j in range(4):
        z=np.concatenate([v for dep,v,y in rows if dep==j]);y=np.concatenate([y for dep,v,y in rows if dep==j])
        if shuffled:y=y[np.random.default_rng(983+j).permutation(len(y))]
        A.append(z);Y.append(y)
    z=np.concatenate(A).astype(np.float64);y=np.concatenate(Y).astype(np.float32)
    gram=z.T@z
    coeff=np.linalg.solve(gram+np.eye(rank)*(.05*np.trace(gram)/rank),z.T@y)
    return (sketch@mx.array(coeff.astype(np.float32))).T

print("fit tasks",len(train),"dev",len(dev),"held",len(held),flush=True)
base,rows=evaluate(train,True)
delta=fit(rows,False);shuffle=fit(rows,True)
shuffle=shuffle*mx.sqrt(mx.sum(delta**2)/mx.maximum(mx.sum(shuffle**2),1e-12))
mx.eval(delta,shuffle)
del rows
control,_=evaluate(dev)
scales=[0.,.125,.5,1.]
scores={}
for scale in scales:
    install(delta,scale)
    result,_=evaluate(dev)
    if scale==0:assert result==control
    scores[str(scale)]=result
    print("dev",scale,result["mean_prefix"],flush=True)
best=max(scales,key=lambda k:scores[str(k)]["mean_prefix"])
# Predeclare .125 for a held diagnostic and matched shuffled control when baseline wins.
diagnostic=best or .125
results={}
for tag,update,scale in [("original",delta,0.),("candidate",delta,diagnostic),("shuffled",shuffle,diagnostic)]:
    merged=install(update,scale)
    result,_=evaluate(held)
    error=None
    if scale:
        qdelta=dense(projections[down_key],4).astype(mx.float32)-dense(packed(original),4).astype(mx.float32)
        error=float(mx.sqrt(mx.sum((qdelta-scale*update)**2)/mx.sum((scale*update)**2)).item())
    results[tag]=dict(**result,relative_quantization_error=error)
    print("held",tag,result["mean_prefix"],flush=True)
report=dict(architecture="Qwen 27B Q4 fitted FFN, self-fed four steps, Q3 compact readout",seed=12071,rank=rank,warm=args.warm,task_counts=[len(train),len(dev),len(held)],train=base,dev=scores,selected_scale=best,diagnostic_scale=diagnostic,held=results,student_sha256=manifest["student_sha256"],embedding_sha256=digest(args.embed),head_sha256=digest(args.head),readout_sha256=digest(args.readout),scope="Recorded code only. Uses a true generated-token warm prefix with original absolute RoPE positions; prompt KV is absent. Evaluates fixed starts and equally weights tasks. Does not measure native serving speed.")
args.output.write_text(json.dumps(report,indent=2)+"\n")
