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
parser.add_argument("--objective", choices=("score", "state", "margin", "rival-distillation", "suffix-ffn", "capture-readout", "retrieval"), default="state")
parser.add_argument("--student-out", type=Path, help="Export the selection-winning rival-distilled student")
parser.add_argument("--retrieval-sidecar", type=Path, help="Frozen candidate retrieval sidecar")
parser.add_argument("--wide-positions", type=int, choices=range(4), default=3,
                    help="Number of full-width leading proposals for suffix-ffn")
parser.add_argument("--suffix-out", type=Path, help="Export the development-selected suffix block")
args = parser.parse_args()
if args.student_out is not None and args.objective != "rival-distillation":
    parser.error("--student-out requires --objective rival-distillation")
if (args.suffix_out is not None or args.wide_positions != 3) and args.objective != "suffix-ffn":
    parser.error("--suffix-out and --wide-positions require --objective suffix-ffn")
if (args.retrieval_sidecar is not None) != (args.objective == "retrieval"):
    parser.error("--objective retrieval requires --retrieval-sidecar")
retrieval = None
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

def step(h, ids, offset, cache, mask, keep_logits=False, ffn=None):
    x, z = project(h, ids)
    k, v = kv(z, offset)
    k, v = (mx.concatenate([a, b], axis=2) for a, b in zip(cache, (k, v)))
    qg = qmv(z, projections[attn + "q_proj"]).reshape(len(ids), 1, 24, 512)
    q, gate = mx.split(qg, 2, axis=-1)
    q = rope(norm(q, attn + "q_norm").transpose(0, 2, 1, 3), offset)
    a = mx.fast.scaled_dot_product_attention(q, k, v, scale=256**-.5, mask=mask).transpose(0, 2, 1, 3).reshape(len(ids), 1, -1)
    x = x + qmv(a * mx.sigmoid(gate.reshape(a.shape)), projections[attn + "o_proj"])
    z = norm(x, layer + "post_attention_layernorm")
    weights = projections if ffn is None else ffn
    activation = nn.silu(qmv(z, weights[mlp + "gate_proj"])) * qmv(z, weights[mlp + "up_proj"])
    update = qmv(activation, weights[down_key])
    pre = x + update
    hidden = norm(pre, "norm")
    if retrieval is None:
        logits = qmv(hidden, head, 3).astype(mx.float32) + bias
        pred = vocab_ids[mx.argmax(logits, axis=-1)]
    else:
        factors, candidates = retrieval
        z = (hidden.astype(mx.float32) - factors["center"]).astype(dtype) @ factors["encoder"]
        coarse = qmv(z, triple(factors), 8).astype(mx.float32) + factors["intercept"]
        rows = mx.sort(mx.argpartition(-coarse[:, 0], kth=candidates-1, axis=1)[:, :candidates], axis=1)
        logits = qmv(hidden, tuple(w[rows] for w in head), 3).astype(mx.float32) + bias[rows][:, None, :]
        pred = vocab_ids[mx.take_along_axis(rows, mx.argmax(logits, axis=-1), axis=1)]
    return hidden, pred, (k, v), activation, pre, logits if keep_logits else None, update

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
def evaluate(keys, collect=False, *, ffn=None, capture_ffn=False, capture_readout=False):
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
            hidden, ids, cache, act, pre, logits, update = step(
                hidden, ids, off+j, cache, mask, collect and args.objective in ("margin", "rival-distillation"),
                ffn if j >= args.wide_positions else None,
            )
            if capture_readout and alive.any():
                captured.append((np.asarray(hidden[:, 0].astype(mx.float32))[alive],
                                 np.asarray(ids[:, 0])[alive], np.full(int(alive.sum()), j, np.uint8)))
            if capture_ffn and alive.any():
                captured.append((np.asarray(act[:, 0].astype(mx.float32))[alive],
                                 np.asarray(update[:, 0].astype(mx.float32))[alive]))
            if collect and args.objective == "rival-distillation":
                scores = logits[:, 0, :]
                gold = token_index[gather(1, j+1, j+2)[:, 0]]
                use = alive & (gold >= 0)
                if use.any():
                    target = mx.array(np.maximum(gold, 0))
                    masked = mx.where(mx.arange(scores.shape[1])[None, :] == target[:, None],
                                      -float("inf"), scores)
                    rivals = mx.argpartition(-masked, kth=7, axis=1)[:, :8]
                    rows = mx.concatenate([target[:, None], rivals], axis=1)
                    branch = mx.take_along_axis(scores, rows, axis=1)
                    features = act[:, 0, :].astype(mx.float32) @ sketch
                    captured.append(tuple(np.asarray(v)[use] for v in
                                          (features, pre[:, 0].astype(mx.float32), rows, branch)))
            elif collect:
                # h[i] is the row preceding anchor i. h[i+j+1] scores the next target token.
                goal = mx.array(gather(2,j+1,j+2)).astype(mx.float32)/gamma
                y = mx.fast.rms_norm(goal,None,eps)*mx.sqrt(mx.mean(pre.astype(mx.float32)**2,axis=-1,keepdims=True)+eps)-pre.astype(mx.float32)
                if args.objective=="margin":
                    gold = gather(1,j+1,j+2)[:,0]
                    target = token_index[gold]
                    branch_logits = logits[:,0,:]
                    top = mx.argmax(branch_logits,axis=-1)
                    batch_idx = mx.arange(len(ix))
                    valid = target >= 0
                    target_idx=mx.array(np.maximum(target,0))
                    row=lambda i: dense(tuple(w[i] for w in head),3).astype(mx.float32)
                    direction=(row(target_idx)-row(top))*gamma
                    residual=pre[:,0,:].astype(mx.float32)
                    magnitude=mx.sqrt(mx.mean(residual**2,axis=-1,keepdims=True)+eps)
                    unit=residual/magnitude
                    gradient=(direction-unit*mx.mean(direction*unit,axis=-1,keepdims=True))/magnitude
                    gap=branch_logits[batch_idx,top]-branch_logits[batch_idx,target_idx]
                    # Minimum-norm local correction of a misranked pair; anchor
                    # already-correct and out-of-shortlist rows with a zero correction.
                    strength=mx.where((top!=target_idx)&mx.array(valid),mx.minimum(gap+0.25,4.),0.)
                    y=(gradient*strength[:,None]/mx.maximum(mx.sum(gradient**2,axis=-1,keepdims=True),1e-6))[:,None,:]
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

if args.objective == "retrieval":
    artifact = json.loads((args.retrieval_sidecar/"retrieval.json").read_text())
    payload = args.retrieval_sidecar/"retrieval.safetensors"
    assert artifact["version"] == 1 and artifact["payload_sha256"] == digest(payload)
    assert artifact["parent_sha256"] == digest(args.readout)
    parent = evaluate(held)[0]
    retrieval = mx.load(str(payload)), artifact["candidates"]
    candidate = evaluate(held)[0]
    args.output.write_text(json.dumps(dict(scope="Self-fed four-step diagnostic using a frozen retrieval sidecar with verified full teacher KV; parent and candidate evaluated in the same batched MLX graph shapes.",
        manifest=artifact, tasks=len(held), parent=parent, candidate=candidate), indent=2)+"\n")
    print("parent",parent["mean_prefix"],"retrieval",candidate["mean_prefix"],flush=True)
    raise SystemExit(0)

if args.objective == "score":
    stats, _ = evaluate(held)
    args.output.write_text(json.dumps(dict(student_sha256=manifest["student_sha256"], diagnostic=stats),
                                      indent=2) + "\n")
    raise SystemExit(0)

if args.objective == "rival-distillation":
    from fit_rival_distillation import fit_update
    base_train, examples = evaluate(train, collect=True)
    delta, losses = fit_update(examples, head, gamma, sketch)
    scores = {}
    for scale in (0., .25, .5, 1., 2.):
        install(delta, scale)
        scores[scale] = evaluate(dev)[0]
    selected = max(scores, key=lambda scale: scores[scale]["mean_prefix"])
    install(delta, 0.)
    control = evaluate(held)[0]
    selected_weight = install(delta, selected)
    exported_sha = None
    if args.student_out and selected:
        args.student_out.mkdir(parents=True, exist_ok=False)
        output_weights = dict(raw)
        output_weights["mtp." + down_key + ".weight"] = selected_weight
        payload = args.student_out / "ax-draft.safetensors"
        mx.save_safetensors(str(payload), output_weights)
        exported_sha = digest(payload)
        (args.student_out / "results.json").write_text(json.dumps(
            {name: splits[name] for name in ("fit", "selection", "held")}, indent=2) + "\n")
        (args.student_out / "ax-draft.json").write_text(
            json.dumps(dict(manifest, student_sha256=exported_sha), indent=2) + "\n")
    measured = evaluate(held)[0] if selected else control
    result = dict(scope="Training uses reached code anchors, correct next teacher token and eight distinct top rivals. Optimizes a rank-64 FFN correction over frozen parent states. Folded weight is requantized to Q4 before each four-step self-fed evaluation. Zero scale wins ties. Diagnostic tasks were seen in earlier experiments.",
                  context_sha256=digest(args.context/"capture.json"), student_sha256=manifest["student_sha256"],
                  head_sha256=digest(args.head), readout_sha256=digest(args.readout),
                  fit_tasks=len(train), selection_tasks=len(dev), diagnostic_tasks=len(held),
                  fit_states=sum(len(e[0]) for e in examples), training_prefix=base_train["mean_prefix"],
                  training_losses=losses, selection=scores, selected_scale=selected, exported_sha256=exported_sha,
                  diagnostic_control=control, diagnostic_selected=measured)
    args.output.write_text(json.dumps(result, indent=2)+"\n")
    print("scale", selected, "diagnostic", control["mean_prefix"], measured["mean_prefix"], flush=True)
    raise SystemExit(0)

if args.objective == "capture-readout":
    args.output.mkdir(parents=True, exist_ok=False)
    for split_name, keys in (("fit", train), ("selection", dev), ("diagnostic", held)):
        stats, groups = evaluate(keys, capture_readout=True)
        hidden, token, depth = (np.concatenate(item) for item in zip(*groups))
        np.savez(args.output / (split_name + ".npz"), hidden=hidden, token=token, depth=depth)
        print(split_name, len(token), stats["mean_prefix"], flush=True)
    provenance = {"context_sha256": digest(args.context/"capture.json"), "head_sha256": digest(args.head),
                  "readout_sha256": digest(args.readout), "student_sha256": digest(student_file),
                  "tasks": {"fit": train, "selection": dev, "diagnostic": held}}
    (args.output/"provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    raise SystemExit(0)

if args.objective == "suffix-ffn":
    from fit_suffix_ffn import screen
    report = screen(evaluate, train, dev, held, raw, manifest, args.suffix_out, args.wide_positions)
    report.update(context_sha256=digest(args.context/"capture.json"),
                  readout_sha256=digest(args.readout), student_sha256=digest(student_file))
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    raise SystemExit(0)

print("fit tasks",len(train),"dev",len(dev),"held",len(held),flush=True)
base,rows=evaluate(train,True)
delta=fit(rows,False);shuffle=fit(rows,True)
shuffle=shuffle*mx.sqrt(mx.sum(delta**2)/mx.maximum(mx.sum(shuffle**2),1e-12))
mx.eval(delta,shuffle)
del rows
control,_=evaluate(dev)
scales=[0.,.125,.5,1.] if args.objective=="state" else [0.,1.,4.,16.]
scores={}
for scale in scales:
    install(delta,scale)
    result,_=evaluate(dev)
    if scale==0:assert result==control
    scores[str(scale)]=result
    print("dev",scale,result["mean_prefix"],flush=True)
best=max(scales,key=lambda k:scores[str(k)]["mean_prefix"])
# Predeclare .125 for a held diagnostic and matched shuffled control when baseline wins.
diagnostic=best or scales[1]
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
report=dict(objective=args.objective,context_binding_sha256=digest(args.context/"capture.json"),architecture="Qwen 27B Q4 fitted FFN, self-fed four steps, Q3 compact readout",seed=12071,rank=rank,warm=args.warm,task_counts=[len(train),len(dev),len(held)],train=base,dev=scores,selected_scale=best,diagnostic_scale=diagnostic,held=results,student_sha256=manifest["student_sha256"],embedding_sha256=digest(args.embed),head_sha256=digest(args.head),readout_sha256=digest(args.readout),scope="Recorded code only. Uses recaptured prompt predecessor hidden rows and all committed generated rows for each starting KV. Right-padding is attention-masked. Evaluates fixed starts and equally weights tasks. Does not measure native serving speed.")
args.output.write_text(json.dumps(report,indent=2)+"\n")
