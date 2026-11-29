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

bits_by_weight = {}
def qmv(x, w, bits=4):
    bits = bits_by_weight.get(id(w),bits)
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
    if use_qkv:
        qs,ks,vs=mx.split(qmv(z,projection_groups["qkv"]),qkv_offsets,axis=-1)
        k=rope(norm(ks.reshape(len(ids),1,4,256),attn+"k_norm").transpose(0,2,1,3),offset)
        v=vs.reshape(len(ids),1,4,256).transpose(0,2,1,3)
    else:
        qs=qmv(z,projections[attn+"q_proj"])
        k,v=kv(z,offset)
    k,v=(mx.concatenate([a,b],axis=2) for a,b in zip(cache,(k,v)))
    qg=qs.reshape(len(ids),1,24,512)
    q, gate = mx.split(qg, 2, axis=-1)
    q = rope(norm(q, attn + "q_norm").transpose(0, 2, 1, 3), offset)
    a = mx.fast.scaled_dot_product_attention(q, k, v, scale=256**-.5).transpose(0, 2, 1, 3).reshape(len(ids), 1, -1)
    x = x + qmv(a * mx.sigmoid(gate.reshape(a.shape)), projections[attn + "o_proj"])
    z = norm(x, layer + "post_attention_layernorm")
    if use_ffn:
        gate,up=mx.split(qmv(z,projection_groups["ffn"]),2,axis=-1)
    else:
        gate=qmv(z,projections[mlp+"gate_proj"])
        up=qmv(z,projections[mlp+"up_proj"])
    activation=nn.silu(gate)*up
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

import time,statistics
qkv_keys=[attn+k+"_proj" for k in ("q","k","v")]
qkv_offsets=list(map(int,np.cumsum([projections[k][0].shape[0] for k in qkv_keys])[:-1]))
def stack(keys):
    return tuple(mx.concatenate([projections[k][j] for k in keys],axis=0) for j in range(3))
projection_groups={"qkv":stack(qkv_keys),"ffn":stack([mlp+"gate_proj",mlp+"up_proj"])}
mx.eval(projection_groups)
modes={"separate":(False,False),"qkv":(True,False),"ffn":(False,True),"both":(True,True)}
def trace(name,i):
    start,tokens,h=tasks[name]
    off=start+i-1
    _,z=project(mx.array(h[i-12:i][None]).astype(dtype),mx.array(tokens[i-12:i][None]))
    cache=kv(z,off-12)
    state=mx.array(h[i:i+1][None]).astype(dtype)
    token=mx.array(tokens[i:i+1][None])
    mx.eval(*cache,state,token)
    trace=[]
    begin=time.perf_counter_ns()
    for j in range(4):
        state,token,cache,_,_=step(state,token,off+j,cache)
        trace.append(token)
    mx.eval(state,*cache,*trace)
    elapsed=(time.perf_counter_ns()-begin)/1e6
    return elapsed,[int(x.item()) for x in trace],np.asarray(state.astype(mx.float32))
rng=np.random.default_rng(13298)
measure={k:[] for k in modes}
checks={k:dict(tokens=0,hidden=0,max_abs=0.) for k in modes}
for rep,name in enumerate([dev[0]]+dev+dev):
    pos=candidates[name][(rep//len(dev))%len(candidates[name])]
    observed={}
    for mode in rng.permutation(list(modes)):
        use_qkv,use_ffn=modes[mode]
        ms,seq,h=trace(name,pos)
        if rep:measure[mode].append(ms)
        observed[mode]=(seq,h)
    if rep:
        for mode,(seq,h) in observed.items():
            ref,r=observed["separate"]
            c=checks[mode]
            c["tokens"]+=sum(a==b for a,b in zip(seq,ref))
            c["hidden"]+=int(np.array_equal(h,r))
            c["max_abs"]=max(c["max_abs"],float(np.max(abs(h-r))))
n=len(measure["separate"])
out=dict(device="Apple M4",scope="Four recurrent draft proposals, synchronized singleton starting states with 12-token generated KV, paired randomized order across 18 development code tasks, two positions per task. Timing excludes KV preparation and target verification.",student_sha256=manifest["student_sha256"],samples=n,tokens_per_mode=n*4,results={mode:dict(median_ms=statistics.median(v),median_paired_ms_vs_separate=statistics.median(a-b for a,b in zip(v,measure["separate"])),ms=v,check=checks[mode]) for mode,v in measure.items()})
args.output.write_text(json.dumps(out,indent=2)+"\n")
print([(k,v["median_ms"],v["check"]) for k,v in out["results"].items()])
