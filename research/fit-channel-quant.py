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
parser.add_argument("--context", type=Path, required=True)
parser.add_argument("--objective", choices=("state", "margin"), default="state")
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

def qmv(x, w, bits=3):
    return mx.quantized_matmul(x, w[0], scales=w[1], biases=w[2], group_size=64, bits=bits)

def triple(d):
    return tuple(d[k] for k in ("weight", "scales", "biases"))

def packed(w):
    return mx.quantize(w.astype(dtype), group_size=64, bits=3)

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
token_index = np.full(len(id_map),-1,np.int32)
token_index[output_ids] = np.arange(len(output_ids))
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

def step(h, ids, offset, cache, mask, keep_logits=False):
    x, z = project(h, ids)
    k, v = kv(z, offset)
    k, v = (mx.concatenate([a, b], axis=2) for a, b in zip(cache, (k, v)))
    qg = qmv(z, projections[attn + "q_proj"]).reshape(len(ids), 1, 24, 512)
    q, gate = mx.split(qg, 2, axis=-1)
    q = rope(norm(q, attn + "q_norm").transpose(0, 2, 1, 3), offset)
    a = mx.fast.scaled_dot_product_attention(q, k, v, scale=256**-.5, mask=mask).transpose(0, 2, 1, 3).reshape(len(ids), 1, -1)
    x = x + qmv(a * mx.sigmoid(gate.reshape(a.shape)), projections[attn + "o_proj"])
    z = norm(x, layer + "post_attention_layernorm")
    activation = nn.silu(qmv(z, projections[mlp + "gate_proj"])) * qmv(z, projections[mlp + "up_proj"])
    pre = x + qmv(activation, projections[down_key])
    hidden = norm(pre, "norm")
    logits = qmv(hidden, head, 3).astype(mx.float32) + bias
    pred = vocab_ids[mx.argmax(logits, axis=-1)]
    return hidden, pred, (k, v), activation, pre, logits if keep_logits else None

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
                tasks[name] = (start, ids, h, ts[:start], np.load(args.context/(name+".npy")))
                assert tasks[name][4].shape == (start-1,5120)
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
        # Rebuild all committed MTP KV from true predecessor hidden/next-token pairs.
        # Right-pad the cache batch and explicitly exclude its padding at every step.
        lengths = np.array([s[0]-1+i for s,i in zip(source,ix)])
        limit = int(lengths.max())
        hist = np.zeros((len(ix),limit,5120),np.float16)
        history_tokens = np.zeros((len(ix),limit),np.int32)
        for n,(s,i) in enumerate(zip(source,ix)):
            start, generated, recorded, prompt, prompt_h = s
            hist[n,:start-1] = prompt_h
            hist[n,start-1:lengths[n]] = recorded[:i]
            history_tokens[n,:start-1] = prompt[1:]
            history_tokens[n,start-1:lengths[n]] = generated[:i]
        _,z=project(mx.array(hist).astype(dtype),mx.array(history_tokens))
        cache=kv(z,0)
        off=mx.array(lengths.astype(np.int32))
        history_mask = mx.array(np.arange(limit)[None,:] < lengths[:,None])
        hidden = mx.array(gather(2,0,1)).astype(dtype)
        ids = mx.array(gather(1,0,1))
        alive = np.ones(len(ix),bool)
        length = np.zeros(len(ix),int)
        for j in range(4):
            mask=mx.concatenate([history_mask,mx.ones((len(ix),j+1),dtype=mx.bool_)],axis=-1)[:,None,None,:]
            hidden, ids, cache, act, pre, logits = step(hidden,ids,off+j,cache,mask,collect and args.objective=="margin")
            if collect:
                active=np.asarray(act[:,0,:].astype(mx.float32))[alive]
                captured.append((np.abs(active).sum(axis=0,dtype=np.float64),len(active)))
            correct = np.asarray(ids)[:,0] == gather(1,j+1,j+2)[:,0]
            alive &= correct
            hit[j] += alive.sum()
            length += alive
        for (k,_),n in zip(chunk,length):
            counts[k].append(int(n))
    per = {k:float(np.mean(v)) for k,v in counts.items()}
    return dict(anchors=len(samples),prefix_hits=hit.tolist(),mean_prefix=float(np.mean(list(per.values()))),per_task=per),captured


base,features=evaluate(train,True)
n=sum(n for _,n in features)
activation=np.sum([x for x,_ in features],axis=0)/n
col=np.asarray(mx.mean(mx.abs(original.astype(mx.float32)),axis=0))
assert np.all(activation>0) and np.all(col>0) and n>0
# Multiplying up rows and inversely scaling down columns is a diagonal
# reparameterization of the gated FFN. Row-permute gate/up in lockstep.
channel_keys=[mlp+"gate_proj",mlp+"up_proj",down_key]
def transform(mode):
    scale,order=mode
    gain=(activation/np.median(activation))**scale
    gain=np.clip(gain,.25,4)
    permutation=np.arange(len(col),dtype=np.int32)
    if order=="weight":permutation=np.argsort(col,kind="stable").astype(np.int32)
    if order=="activation":permutation=np.argsort(activation,kind="stable").astype(np.int32)
    if order=="shuffled":permutation=np.random.default_rng(11977).permutation(permutation)
    p=mx.array(permutation);g=mx.array(gain[:,None],mx.float32)
    gate,up,down=(raw["mtp."+k+".weight"] for k in channel_keys)
    # Smooth larger activations into smaller upstream values so the inverse
    # factor gives the corresponding downstream columns more quantizer range.
    updated=[gate[p],(up.astype(mx.float32)/g).astype(dtype)[p],(down.astype(mx.float32)*g.T).astype(dtype)[:,p]]
    for k,new in zip(channel_keys,updated):
        projections[k]=packed(new)
    mx.eval(projections)
    return updated
modes={"plain":(0.,"original"),"balance025":(.25,"original"),"balance05":(.5,"original"),"weight_order":(0.,"weight"),"activation_order":(0.,"activation"),"balance025_order":(.25,"activation")}
dev_results={}
for name,mode in modes.items():
    transform(mode)
    dev_results[name]=evaluate(dev)[0]
    print("dev",name,dev_results[name]["mean_prefix"],flush=True)
best=max(modes,key=lambda k:dev_results[k]["mean_prefix"])
held_results={}
for name,mode in [("plain",modes["plain"]),("selected",modes[best]),("shuffle",(modes[best][0],"shuffled"))]:
    updated=transform(mode)
    if name=="selected" and best!="plain":
        dest=args.output.parent/"channel-q3-block"
        dest.mkdir(exist_ok=True)
        side=dict(raw)
        for k,new in zip(channel_keys,updated):side["mtp."+k+".weight"]=new
        mx.save_safetensors(str(dest/"ax-draft.safetensors"),side)
        m=dict(manifest,student_sha256=digest(dest/"ax-draft.safetensors"))
        (dest/"ax-draft.json").write_text(json.dumps(m,indent=2)+"\n")
    held_results[name]=evaluate(held)[0]
    print("held",name,held_results[name]["mean_prefix"],flush=True)
args.output.write_text(json.dumps(dict(scope="Affine Q3 down-projection channel scaling/permutation study, fixed 49k Q3 readout, recorded code continuations, mixed-provenance full prompt KV; no target verification.",calibration_rows=n,fit_tasks=len(train),dev_tasks=len(dev),held_tasks=len(held),student_sha256=manifest["student_sha256"],selected=best,modes=modes,dev=dev_results,held=held_results),indent=2)+"\n")
