"""Check compact-row retrieval of recorded native MTP winners by request domain."""
import argparse
import hashlib
import json
from pathlib import Path

import mlx.core as mx
import numpy as np

from screen_factorized_readout import digest, qmm


def json_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for key in ("profiles", "prompts", "planes", "readout", "head", "output"):
        ap.add_argument("--"+key, type=Path, required=True)
    ap.add_argument("--sidecar", nargs="+", type=Path, required=True)
    ap.add_argument("--export-rows", type=Path, help="Save native draft states with family and domain labels")
    args = ap.parse_args()
    bank = {r["id"]: r for r in json_rows(args.prompts)}
    vocab = json.loads(args.readout.read_text())
    row_for = {token:i for i,token in enumerate(vocab["tokens"])}
    hidden, winners, domains, depths, native_ids, native_scores = [], [], [], [], [], []
    families=[]
    profiles = json_rows(args.profiles)
    assert len(profiles) == len(bank) and {r["id"] for r in profiles} == set(bank)
    for profile in profiles:
        data = bank[profile["id"]]
        prompt_hash = hashlib.sha256(np.array(data["input_ids"], dtype="<u4").tobytes()).hexdigest()
        for w in profile["draft_position_trace"]:
            states = np.load(args.planes/f"{prompt_hash}-{w['offset']}-{w['remaining']}.npy")
            assert states.shape == (2,min(len(w["learned"]),len(w["published"])),5120)
            for j,(proposal,gold) in enumerate(zip(w["learned"],w["published"])):
                if proposal in w["terminal"] or gold in w["terminal"] or (j==w["accepted"] and proposal==gold):
                    break
                rivals=w["rival_ids"][8*j:8*j+8]
                assert proposal in rivals
                native_ids.append([row_for[k] for k in rivals])
                native_scores.append(w["rival_scores"][8*j:8*j+8])
                hidden.append(states[0,j]);winners.append(row_for[proposal])
                domains.append(data["domain"]);depths.append(j);families.append(data["family"])
    x=np.array(hidden, np.float32)
    row_ids=np.array(native_ids); scores=np.array(native_scores,np.float32)
    winners=np.array(winners);domains=np.array(domains)
    src=mx.load(str(args.head))
    w8=tuple(src[k] for k in ("weight","scales","biases"))
    full=mx.quantize(mx.dequantize(*w8,group_size=64,bits=8).astype(mx.bfloat16),group_size=64,bits=3)
    bias=mx.array(vocab["bias"],mx.float32)
    # All captured rival logits must bind to the exact head before using their
    # winner IDs as reference labels across these different request domains.
    max_error=0.
    for i in range(0,len(x),12):
        for j in range(i,min(len(x),i+12)):
            h=mx.array(x[j:j+1]).astype(mx.bfloat16)
            ix=mx.array(row_ids[j])
            bound=np.asarray(qmm(h,tuple(w[ix] for w in full),3).astype(mx.float32)+bias[ix]).ravel()
            max_error=max(max_error,float(np.abs(bound-scores[j]).max()))
    if max_error!=0.:
        raise ValueError(f"native rival logits do not match supplied head: {max_error}")
    if args.export_rows is not None:
        with args.export_rows.open("xb") as dst:
            np.savez(dst, hidden=x, token=np.asarray(vocab["tokens"])[winners], depth=np.array(depths),
                     domain=domains, family=np.array(families), parent_sha256=digest(args.readout),
                     head_sha256=digest(args.head), profiles_sha256=digest(args.profiles))
    result={}
    for folder in args.sidecar:
        meta=json.loads((folder/"retrieval.json").read_text())
        assert digest(args.readout)==meta["parent_sha256"] and digest(folder/"retrieval.safetensors")==meta["payload_sha256"]
        f=mx.load(str(folder/"retrieval.safetensors"));packed=tuple(f[k] for k in ("weight","scales","biases"))
        places=[]
        for i in range(0,len(x),16):
            h=mx.array(x[i:i+16])
            z=(h-f["center"]).astype(mx.bfloat16)@f["encoder"]
            logits=np.asarray(qmm(z,packed,8).astype(mx.float32)+f["intercept"])
            value=logits[np.arange(len(logits)),winners[i:i+len(logits)],None]
            places.extend(np.count_nonzero(logits>=value,axis=1).tolist())
        places=np.array(places);k=meta["candidates"]
        def summarize(mask):
            return dict(rows=int(mask.sum()),covered=int(np.count_nonzero((places<=k)&mask)),worst_rank=int(places[mask].max()))
        result[str(k)]=dict(rank=meta["rank"],artifact_sha256=meta["payload_sha256"],
                             domains={d:summarize(domains==d) for d in sorted(set(domains))},
                             total=summarize(np.ones(len(places),bool)))
    report=dict(scope="Retrospective coverage of native parent winners at reached positions. Ties at the retrieval cutoff counted adversely. Offline; this measures coverage of candidate sets, not serving latency or token-stream parity.",requests=len(bank),native_profile_sha256=digest(args.profiles),readout_sha256=digest(args.readout),verified_logits=len(x)*8,max_abs_rival_error=max_error,results=result)
    args.output.write_text(json.dumps(report,indent=2)+"\n")
    print(result,flush=True)


if __name__=="__main__":
    main()
