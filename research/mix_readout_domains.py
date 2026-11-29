"""Add disjoint native chat and math families to an existing code-only readout split."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def family_order(name):
    return hashlib.sha256(("tendem-readout-family-v1/" + name).encode()).digest()


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for key in ("code", "native", "output"):
        ap.add_argument("--"+key,type=Path,required=True)
    a=ap.parse_args()
    provenance=json.loads((a.code/"provenance.json").read_text())
    splits=("fit","selection","diagnostic")
    # Keep the original code split exactly. Native programming tasks were
    # captured on overlapping MBPP prompts and must not enter a second split.
    with np.load(a.native) as native:
        assert str(native["parent_sha256"])==provenance["readout_sha256"]
        assert str(native["head_sha256"])==provenance["head_sha256"]
        domains=native["domain"];families=native["family"]
        assignments={k:[] for k in splits}
        for domain in ("chat","math"):
            unique=sorted(set(families[domains==domain].tolist()),key=family_order)
            if len(unique)<3:
                raise ValueError(f"Need at least three {domain} families")
            n=max(1,len(unique)//4)
            for split,chunk in zip(splits,(unique[2*n:],unique[:n],unique[n:2*n])):
                assignments[split].extend(chunk)
        union=set().union(*(set(v) for v in assignments.values()))
        assert len(union)==sum(map(len,assignments.values()))
        assert not union.intersection(set().union(*(set(v) for v in provenance["tasks"].values())))
        a.output.mkdir(parents=True,exist_ok=False)
        provenance["native_profiles_sha256"]=str(native["profiles_sha256"])
        provenance["domain_rows"]={}
        for split in splits:
            pick=np.isin(families,assignments[split])
            with np.load(a.code/(split+".npz")) as data:
                labels=np.concatenate([np.full(len(data["token"]),"coding"),domains[pick]])
                output={k:np.concatenate([data[k],native[k][pick]]) for k in ("hidden","token","depth")}
                np.savez(a.output/(split+".npz"),**output,domain=labels)
            provenance["tasks"][split]+=assignments[split]
            provenance["domain_rows"][split]={name:int((labels==name).sum()) for name in ("coding","chat","math")}
    (a.output/"provenance.json").write_text(json.dumps(provenance,indent=2)+"\n")


if __name__=="__main__":
    main()
