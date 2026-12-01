"""Overlap of the release training text with the first holdout and the task-quality problems -> results/release-receipts."""
import collections, json, os, re
from transformers import AutoTokenizer
from datasets import load_dataset
W = "/workspace/tendem-v2"; OUT = W + "/clean/results/release-receipts"; os.makedirs(OUT, exist_ok=True)
tok = AutoTokenizer.from_pretrained("/dev/shm/axm/27b-nvfp4", local_files_only=True)
def user(text): return text.split("<|im_start|>user\n", 1)[-1].split("<|im_end|>", 1)[0].strip()
train, origin = [], []
for line in open(W + "/data/regen-release.jsonl", "rb").readlines():
    row = json.loads(line)
    for turn in row.get("conversations") or row.get("messages") or []:
        if isinstance(turn, dict) and turn.get("role") == "user" and isinstance(turn.get("content"), str): train.append(turn["content"].strip()); origin.append(row["id"].split(":", 1)[0])
seen = set(train)
PREFIX = ("Complete the following Python function. Reply with the full function in a ```python code block.",
          "Solve the problem step by step, then give the final answer on the last line as '#### <number>'.")
def shingles(text):
    for prefix in PREFIX: text = text.replace(prefix, " ")
    words = re.findall(r"[a-z0-9]+", text.lower())
    return {hash(tuple(words[i:i + 5])) for i in range(max(1, len(words) - 4))}
index = collections.defaultdict(set)
for n, text in enumerate(train):
    for h in shingles(text): index[h].add(n)
def check(prompts):
    best, sources = [], collections.Counter()
    for p in prompts:
        own = shingles(p); shared = collections.Counter()
        for h in own:
            for n in index.get(h, ()): shared[n] += 1
        best.append(max(shared.values()) / len(own) if shared else 0.0)
        if best[-1] >= 0.5: sources[origin[shared.most_common(1)[0][0]]] += 1
    return {"prompts": len(prompts), "in_the_training_text": sum(p.strip() in seen for p in prompts),
            "sharing_half_of_their_5_word_shingles_with_one_training_prompt": sum(b >= 0.5 for b in best), "source_of_the_closest_training_prompt": dict(sources), "largest_shared_share": round(max(best), 3)}
sets = {"first_holdout": [user(tok.decode(p)) for p in json.load(open(W + "/prompts/holdout-ids200.json"))],
        "second_holdout": [user(tok.decode(p)) for p in json.load(open(W + "/prompts/release-ids200.json"))],
        "humaneval_164": [r["prompt"] for r in load_dataset("openai/openai_humaneval", split="test")],
        "mbpp_sanitized_test_257": [r["prompt"] for r in load_dataset("google-research-datasets/mbpp", "sanitized", split="test")],
        "gsm8k_test_first_500": [r["question"] for r in load_dataset("openai/gsm8k", "main", split="test").select(range(500))]}
report = {"scope": "Overlap of the user turns of the release training text (regen-release.jsonl, 18,000 rows) with the prompts of the two speed "
          "holdouts and with the problem statements of the task-quality sets: exact equality of the stripped text, and the share of a prompt's "
          "5-word shingles found in one training prompt (instruction prefixes removed). Does not compare answers or paraphrases, and does not "
          "cover the public drafter's or the target's own training data.", "training_user_turns": len(train), "distinct": len(seen),
          "sets": {name: check(prompts) for name, prompts in sets.items()}}
json.dump(report, open(OUT + "/release-training-overlap.json", "w"), indent=1); print(json.dumps(report["sets"], indent=0))
