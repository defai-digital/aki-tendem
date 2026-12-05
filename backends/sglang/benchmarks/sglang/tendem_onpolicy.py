#!/usr/bin/env python3
"""On-policy training text from the exact route, with the block starts it realized.

The verified profile of ax-engine-sglang serves the width-eight DFlash2 chain with the token stream of
direct decoding (`tendem_exact.py` measures that on the holdout). This driver answers a prompt file on
that route and records, for every assistant turn, the generated ids and how many tokens each scheduler
step committed. A chain round commits its accepted draft tokens and the target's next token together, so
the last token of every step is where the next draft block started: the anchors a drafter meets in
serving, which uniform anchor sampling in training does not reproduce.

    python benchmarks/sglang/tendem_onpolicy.py generate --source SRC --models M --input prompts.jsonl \\
        --out data/onpolicy.jsonl --gpus 0 1 --window 2048
    python benchmarks/sglang/tendem_onpolicy.py audit --source SRC --models M --data data/onpolicy.jsonl \\
        --sample 200 --out data/onpolicy.audit.json --scope "..."
    python benchmarks/sglang/tendem_onpolicy.py manifest --models M --input prompts.jsonl \\
        --data data/onpolicy.jsonl --out data/onpolicy.manifest.json --scope "..."
    python benchmarks/sglang/tendem_onpolicy.py tokens --models M --data data/onpolicy.jsonl \\
        --out-uniform data/uniform.jsonl --out-realized data/realized.jsonl --out-matched data/matched.jsonl \\
        --out data/tokens.json --scope "..."

Input rows are `{"id", "conversations": [{"role", "content"}, ...]}`; assistant turns in the input are
dropped and written again by the target, greedy, thinking off, EOS respected, at most `--max-new-tokens`
per turn and never past the training window (`--window`), where training truncates. A conversation stops
taking turns once its prompt leaves fewer than `--min-room` tokens of that window. Output rows keep `conversations` for
SpecForge and add `turns` (prompt length and digest, output ids, step sizes, verify count, finish reason).
`tokens` turns that file into the pre-tokenized rows SpecForge trains on (one per answered turn, served
prompt ids plus generated ids): with uniform supervision, with the realized anchors marked, and with as
many randomly placed marks as a control. `generate` resumes by id and refuses an output written under
other settings; a conversation with an empty or thinking-marked answer is dropped whole. `audit` regenerates a seeded sample of turns with direct decoding on the same
profile and counts identical id streams. `manifest` checks the file against its input and writes digests.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import http.client
import json
import os
from pathlib import Path
import random
import signal
import subprocess
import sys
import threading
import time
from types import SimpleNamespace

THINK_MARKERS = ("<think>", "</think>")


def digest(ids):
    return hashlib.sha256(json.dumps(ids).encode()).hexdigest()


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_rows(path, appended=True):
    """JSON lines of a file. An appended file may end in a line cut short by a stop, which is dropped;
    any other file is read to its end, whether or not the last line ends in a newline."""
    rows = []
    with open(path) as handle:
        for line in handle:
            if appended and not line.endswith("\n"):
                break
            if line.strip():
                rows.append(json.loads(line))
    return rows


def drop_torn_tail(path):
    """Cut a file back to its last complete line, so that appending cannot join onto a torn one."""
    with open(path, "rb+") as handle:
        data = handle.read()
        keep = data.rfind(b"\n") + 1
        if keep != len(data):
            handle.truncate(keep)
            print(f"dropped {len(data) - keep} bytes of a torn last line in {path}", flush=True)


TOKENIZER_LOCK = threading.Lock()     # a fast tokenizer is not safe to call from several threads


def prompt_ids(tokenizer, messages):
    with TOKENIZER_LOCK:
        encoded = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                                enable_thinking=False)
    return list(encoded["input_ids"] if hasattr(encoded, "keys") else encoded)


def finish_type(meta):
    reason = meta.get("finish_reason")
    return reason.get("type") if isinstance(reason, dict) else reason


def ended_properly(finish, stopped, tokens, budget):
    """A turn ends at its stop token, or at exactly its budget with the reason `length`."""
    return finish == "stop" and stopped or finish == "length" and not stopped and tokens == budget


def stream_generate(address, input_ids, max_new_tokens, timeout=900):
    """One greedy request; returns output ids, tokens committed per stream event, and the final meta."""
    host, port = address.rsplit(":", 1)
    body = json.dumps({"input_ids": input_ids, "stream": True,
                       "sampling_params": {"temperature": 0, "max_new_tokens": max_new_tokens}})
    connection = http.client.HTTPConnection(host, int(port), timeout=timeout)
    try:
        connection.request("POST", "/generate", body, {"Content-Type": "application/json"})
        response = connection.getresponse()
        if response.status != 200:
            raise RuntimeError(f"HTTP {response.status}: {response.read(300)!r}")
        ids, steps, count, meta, done = [], [], 0, {}, False
        for raw in response:
            if not raw.startswith(b"data:"):
                continue
            payload = raw[5:].strip()
            if payload == b"[DONE]":
                done = True
                break
            event = json.loads(payload)
            if "error" in event:
                raise RuntimeError(str(event["error"])[:300])
            meta = event["meta_info"]
            total = meta["completion_tokens"]
            chunk = list(event.get("output_ids") or [])
            if len(chunk) == total:                 # the server sends everything so far
                if chunk[:len(ids)] != ids:
                    raise RuntimeError("a stream event rewrote tokens it had already sent")
                ids = chunk
            else:                                   # or only what is new
                ids = ids + chunk
            if len(ids) != total or total < count:
                raise RuntimeError(f"stream event carries {len(ids)} ids for {total} completion tokens")
            if total > count:
                steps.append(total - count)
                count = total
        if not done or finish_type(meta) is None:
            raise RuntimeError("the stream ended without its terminal event")
        return ids, steps, meta
    finally:
        connection.close()


def plain_generate(address, input_ids, max_new_tokens, timeout=900):
    host, port = address.rsplit(":", 1)
    body = json.dumps({"input_ids": input_ids,
                       "sampling_params": {"temperature": 0, "max_new_tokens": max_new_tokens}})
    connection = http.client.HTTPConnection(host, int(port), timeout=timeout)
    try:
        connection.request("POST", "/generate", body, {"Content-Type": "application/json"})
        response = connection.getresponse()
        if response.status != 200:
            raise RuntimeError(f"HTTP {response.status}: {response.read(300)!r}")
        result = json.loads(response.read())
        return list(result["output_ids"]), result["meta_info"]
    finally:
        connection.close()


def trim_stop(ids, stop_ids):
    """Output ids without a trailing stop token, and that token (None when the answer was cut by length)."""
    if ids and ids[-1] in stop_ids:
        return ids[:-1], ids[-1]
    return ids, None


def answer(row, tokenizer, address, args, stop_ids):
    """Write every assistant turn of one conversation on the served route."""
    source = row["conversations"]
    if not source or source[0]["role"] == "assistant":
        return {**row, "status": "error", "error": "starts with an assistant message"}
    messages, turns = [], []
    for message in source:
        if message["role"] == "assistant":
            continue
        if message["role"] not in ("system", "user"):
            return {**row, "status": "error", "error": f"role {message['role']!r}"}
        messages.append({"role": message["role"], "content": message["content"]})
        if message["role"] == "system":
            continue
        ids = prompt_ids(tokenizer, messages)
        room = args.window - len(ids)
        if room < args.min_room:
            messages.pop()          # training would truncate this turn away
            break
        budget = min(args.max_new_tokens, room)     # tokens past the window would be truncated in training
        if len(ids) + budget > args.context_length:
            return {**row, "status": "skipped", "error": f"prompt of {len(ids)} tokens exceeds the served context"}
        try:
            output, steps, meta = stream_generate(address, ids, budget)
        except Exception as error:      # noqa: BLE001 - recorded per row, retried by a later run
            return {**row, "status": "error", "error": f"{type(error).__name__}: {error}"[:400]}
        kept, stop_id = trim_stop(output, stop_ids)
        if not ended_properly(finish_type(meta), stop_id is not None, len(kept), budget):
            return {**row, "status": "skipped", "error": "the finish reason, the last token and the budget disagree"}
        with TOKENIZER_LOCK:
            text = tokenizer.decode(kept, skip_special_tokens=True)
        if not text.strip() or any(marker in text for marker in THINK_MARKERS):
            # the conversation is dropped whole, earlier turns included
            return {**row, "status": "skipped", "error": "empty answer or a thinking marker"}
        turns.append({"prompt_tokens": len(ids), "prompt_sha256": digest(ids), "budget": budget, "output_ids": kept,
                      "stopped": stop_id is not None, "stop_id": stop_id, "steps": steps,
                      "spec_verify_ct": meta.get("spec_verify_ct"),
                      "finish_reason": finish_type(meta)})
        messages.append({"role": "assistant", "content": text})
        if stop_id is None:
            break                   # an answer cut by length is not a history to continue from
    if not turns:
        return {**row, "status": "skipped", "error": "no turn fits the training window"}
    return {"id": row["id"], "conversations": messages, "status": "success", "turns": turns}


def stop_on_signal(signum, frame):
    raise SystemExit(f"signal {signum}")


def server_plan(args, lane):
    """The launch of one server per GPU, and the settings that decide what text a row holds."""
    sys.path.insert(0, str(args.source / "benchmarks/sglang"))
    import bench_27b_nvfp4 as bench

    plan = []
    for gpu in args.gpus:
        options = SimpleNamespace(
            target=args.models / "27b-nvfp4", draft=args.draft or args.models / "27b-dflash2",
            port=args.port + gpu, slots=args.slots, context_length=args.context_length, kv_tokens=args.kv_tokens,
            verified_profile=True, verify_parity=False, mem_fraction_static=args.mem_fraction)
        command, flags, algorithm = bench.launch_config(options, lane)
        if args.max_prefill_tokens is not None:
            command = [*command, "--max-prefill-tokens", str(args.max_prefill_tokens)]
        plan.append({"gpu": gpu, "port": options.port, "command": command, "flags": flags,
                     "algorithm": algorithm, "target": options.target, "draft": options.draft})
    first = plan[0]
    command = ["PORT" if previous == "--port" else word
               for previous, word in zip([""] + first["command"], first["command"])]
    settings = {"lane": lane, "command": command, "flags": first["flags"], "window": args.window,
                "min_room": args.min_room, "max_new_tokens": args.max_new_tokens,
                "draft_sha256": file_sha256(first["draft"] / "model.safetensors")}
    return bench, plan, settings


def launch_servers(args, bench, plan, lane):
    import tendem_quant_check as quant_check
    signal.signal(signal.SIGTERM, stop_on_signal)    # so that `finally` stops the servers, which lead their own sessions
    servers = []
    try:
        for entry in plan:
            env = {k: v for k, v in os.environ.items() if not k.startswith(("FC1_", "AX_", "SGLANG_"))}
            env.update(entry["flags"], HF_HUB_OFFLINE="1", CUDA_VISIBLE_DEVICES=str(entry["gpu"]))
            with (args.log_dir / f"server-{lane}-gpu{entry['gpu']}.log").open("w") as log:
                servers.append(subprocess.Popen(entry["command"], env=env, stdout=log, stderr=subprocess.STDOUT,
                                                start_new_session=True))
        for process, entry in zip(servers, plan):
            bench.wait_for_server(process, f"http://127.0.0.1:{entry['port']}", entry["target"], entry["algorithm"])
            if entry["algorithm"] is not None:
                log = args.log_dir / f"server-{lane}-gpu{entry['gpu']}.log"
                quant_check.check_lane(log, entry["draft"], entry["flags"])
    except BaseException:
        stop_servers(bench, servers)
        raise
    return servers


def stop_servers(bench, servers):
    for process in servers:
        bench.stop_server(process)


def per_server(addresses, jobs, workers, work):
    """Run `work(address, job)` over the jobs with at most `workers` requests open on any server."""
    def serve(index):
        with ThreadPoolExecutor(max_workers=workers) as pool:
            return list(pool.map(lambda job: work(addresses[index], job), jobs[index::len(addresses)]))
    with ThreadPoolExecutor(max_workers=len(addresses)) as servers:
        shares = list(servers.map(serve, range(len(addresses))))
    return [result for share in shares for result in share]


def tokenizer_of(models):
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(models / "27b-nvfp4", local_files_only=True)
    stop = {tokenizer.eos_token_id, tokenizer.convert_tokens_to_ids("<|im_end|>"),
            tokenizer.convert_tokens_to_ids("<|endoftext|>")} - {None, tokenizer.unk_token_id}
    if tokenizer.convert_tokens_to_ids("<|im_end|>") not in stop:
        raise SystemExit("the tokenizer has no <|im_end|> token")
    return tokenizer, stop


def generate(args):
    tokenizer, stop_ids = tokenizer_of(args.models)
    rows = read_rows(args.input, appended=False)[:args.limit]
    if len({row["id"] for row in rows}) != len(rows):
        raise SystemExit(f"{args.input} repeats an id")
    bench, plan, settings = server_plan(args, "chain8")
    settings["input_sha256"] = file_sha256(args.input)      # a resume answers the same prompts
    record = args.out.with_name(args.out.name + ".settings.json")
    done = set()
    if args.out.exists() and args.out.stat().st_size:
        # rows already written must come from the same route, drafter and limits
        if not record.exists() or json.loads(record.read_text()) != json.loads(json.dumps(settings)):
            raise SystemExit(f"{args.out} holds rows written under other settings than {record} records; "
                             "use a new --out")
        drop_torn_tail(args.out)
        done = {row["id"] for row in read_rows(args.out) if row.get("status") in ("success", "skipped")}
    else:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        record.write_text(json.dumps(settings, indent=1) + "\n")
    todo = [row for row in rows if row["id"] not in done]
    print(f"{len(rows)} inputs, {len(done)} settled, {len(todo)} to answer", flush=True)
    if not todo:
        return 0
    args.log_dir.mkdir(parents=True, exist_ok=True)
    bench.write_json(args.log_dir / "launch-generate.json",
                     [{"gpu": e["gpu"], "command": e["command"], "flags": e["flags"]} for e in plan])
    servers = launch_servers(args, bench, plan, "chain8")
    addresses = [f"127.0.0.1:{entry['port']}" for entry in plan]
    lock, counts, started = threading.Lock(), {"success": 0, "skipped": 0, "error": 0, "tokens": 0}, time.time()
    try:
        with args.out.open("a") as out:
            def work(address, row):
                result = answer(row, tokenizer, address, args, stop_ids)
                with lock:
                    if result["status"] != "error":      # errors stay unsettled, so a rerun retries them
                        out.write(json.dumps(result, ensure_ascii=False) + "\n")
                        out.flush()
                    counts[result["status"]] += 1
                    counts["tokens"] += sum(len(t["output_ids"]) for t in result.get("turns", []))
                    total = counts["success"] + counts["skipped"] + counts["error"]
                    if total % 200 == 0 or result["status"] == "error":
                        rate = counts["tokens"] / (time.time() - started)
                        print(f"{total}/{len(todo)} {counts} {rate:.0f} tok/s"
                              + (f" last error: {result['error']}" if result["status"] == "error" else ""), flush=True)
            per_server(addresses, todo, args.slots, work)
    finally:
        stop_servers(bench, servers)
    print(f"generate done: {counts}", flush=True)
    return 0 if counts["error"] == 0 else 2


def audit(args):
    """Regenerate a seeded sample of turns with direct decoding on the verified profile."""
    tokenizer, _ = tokenizer_of(args.models)
    rows = [row for row in read_rows(args.data) if row.get("status") == "success"]
    sample = random.Random(args.seed).sample(rows, min(args.sample, len(rows)))
    jobs = []
    for row in sample:
        for turn, ids in turn_prompts(row, tokenizer):
            served = row["turns"][turn]
            expected = served["output_ids"] + ([served["stop_id"]] if served["stopped"] else [])
            jobs.append((row["id"], turn, ids, expected, served["budget"]))
    if not jobs:
        raise SystemExit("nothing to audit")
    args.log_dir.mkdir(parents=True, exist_ok=True)
    bench, plan, _ = server_plan(args, "ar")
    servers = launch_servers(args, bench, plan, "ar")
    try:
        def check(address, job):
            row_id, turn, ids, expected, budget = job
            output, _ = plain_generate(address, ids, budget)        # the stop token included, as served
            first = next((i for i, (a, b) in enumerate(zip(output, expected)) if a != b),
                         None if len(output) == len(expected) else min(len(output), len(expected)))
            return {"id": row_id, "turn": turn, "tokens": len(expected), "first_difference": first}
        results = per_server([f"127.0.0.1:{entry['port']}" for entry in plan], jobs, args.audit_concurrency, check)
    finally:
        stop_servers(bench, servers)
    different = [r for r in results if r["first_difference"] is not None]
    report = {"scope": args.scope, "data": str(args.data), "data_sha256": file_sha256(args.data),
              "seed": args.seed, "conversations": len(sample), "turns": len(results),
              "tokens": sum(r["tokens"] for r in results), "audit_concurrency": args.audit_concurrency,
              "max_prefill_tokens": args.max_prefill_tokens,
              "exact_turns": f"{len(results) - len(different)}/{len(results)}", "different": different}
    args.out.write_text(json.dumps(report, indent=1) + "\n")
    print(f"audit: {report['exact_turns']} turns equal direct decoding; wrote {args.out}", flush=True)
    return 1 if different else 0


def round_steps(turn, block):
    """Whether a turn's stream events are its rounds: the prefill token, then one verify round each.

    The server counts one verification per round, so one event more than verifications, none larger
    than the block, means no round was split or merged, short of one of each in the same turn.
    """
    steps, verify = turn["steps"], turn["spec_verify_ct"]
    return bool(steps and steps[0] == 1 and 1 <= min(steps) and max(steps) <= block and verify is not None
                and len(steps) - verify == 1
                and (turn["finish_reason"] == "stop") == bool(turn["stopped"])
                and sum(steps) == len(turn["output_ids"]) + (1 if turn["stopped"] else 0))


def realized_anchors(turn):
    """Output indices a draft block started at: the last token of every step but the final one."""
    anchors, count = [], 0
    for size in turn["steps"][:-1]:
        count += size
        anchors.append(count - 1)
    return anchors


def step_stats(rows, block):
    turns = clean = anchors = tokens = 0
    for row in rows:
        for turn in row["turns"]:
            turns += 1
            tokens += len(turn["output_ids"])
            ok = round_steps(turn, block)
            clean += ok
            anchors += len(realized_anchors(turn)) if ok else 0
    return {"turns": turns, "output_tokens": tokens, "turns_with_round_steps": clean, "realized_anchors": anchors}


def turn_prompts(row, tokenizer):
    """The prompt ids of every answered turn, checked against the digest recorded when it was served."""
    messages, turn = [], 0
    for message in row["conversations"]:
        if message["role"] == "assistant":
            turn += 1
        messages.append(message)
        if message["role"] == "user":
            ids = prompt_ids(tokenizer, messages)
            if digest(ids) != row["turns"][turn]["prompt_sha256"]:
                raise SystemExit(f"{row['id']} turn {turn}: the prompt no longer tokenizes as it was served")
            yield turn, ids


def tokens(args):
    """Pre-tokenized training rows, one per answered turn: the served prompt ids and the generated ids.

    The prompt is unsupervised (loss mask 0); the answer and its stop token are supervised (1). The
    realized file marks with 2 the answer tokens a served draft block started at, which SpecForge with
    the realized-anchor patch draws its anchors from. The matched file marks as many answer tokens per
    row, drawn uniformly (seeded by the row id): the control that separates where the anchors are from
    how many a row has. Its marks differ from the realized ones in shape as well as in alignment with the
    text: realized marks always include the first answer token and lie one to `block` tokens apart. The
    report's `mark_shape` gives, per marked file, the prediction slots after its marks, the answer tokens
    those cover and the rows that mark the first answer token. The three files hold the same rows in the
    same order; they are written beside their final names and renamed together once the report is complete.
    """
    tokenizer, _ = tokenizer_of(args.models)
    rows = [row for row in read_rows(args.data) if row.get("status") == "success"]
    counts = {"rows": 0, "tokens": 0, "supervised_tokens": 0, "realized_anchors": 0}
    excluded = {"events_are_not_rounds": 0, "no_anchor": 0, "longer_than_window": 0}
    families, per_row = {}, []
    shape = {kind: {"prediction_slots": 0, "distinct_targets": 0, "rows_marking_first_token": 0}
             for kind in ("realized", "matched")}
    outputs = {"uniform": args.out_uniform, "realized": args.out_realized, "matched": args.out_matched}
    staged = {name: path.with_name(path.name + ".part") for name, path in outputs.items()}
    handles = {name: path.open("w") for name, path in staged.items()}
    try:
        for row in rows:
            for index, ids in turn_prompts(row, tokenizer):
                turn = row["turns"][index]
                answer_ids = turn["output_ids"] + ([turn["stop_id"]] if turn["stopped"] else [])
                anchors = realized_anchors(turn)
                reason = ("events_are_not_rounds" if not round_steps(turn, args.block) else
                          "no_anchor" if not anchors else
                          "longer_than_window" if len(ids) + len(answer_ids) > args.window else None)
                if reason:
                    excluded[reason] += 1
                    continue
                candidates = range(len(answer_ids) - 1)         # an anchor needs a supervised successor
                if len(set(anchors)) != len(anchors) or not set(anchors) <= set(candidates):
                    raise SystemExit(f"{row['id']} turn {index}: anchors {anchors[-3:]} outside the answer")
                name = f"{row['id']}#{index}"
                marks = {"uniform": [], "realized": anchors,
                         "matched": random.Random(f"{args.seed}:{name}").sample(candidates, len(anchors))}
                for kind, handle in handles.items():
                    mask = [0] * len(ids) + [1] * len(answer_ids)
                    for anchor in marks[kind]:
                        mask[len(ids) + anchor] = 2
                    handle.write(json.dumps({"id": name, "input_ids": ids + answer_ids, "loss_mask": mask}) + "\n")
                for kind, totals in shape.items():
                    blocks = [range(anchor + 1, min(anchor + args.block, len(answer_ids))) for anchor in marks[kind]]
                    totals["prediction_slots"] += sum(len(block) for block in blocks)
                    totals["distinct_targets"] += len(set().union(*blocks))
                    totals["rows_marking_first_token"] += 0 in marks[kind]
                counts["rows"] += 1
                counts["tokens"] += len(ids) + len(answer_ids)
                counts["supervised_tokens"] += len(answer_ids)
                counts["realized_anchors"] += len(anchors)
                per_row.append(len(anchors))
                family = row["id"].split(":")[0]
                families[family] = families.get(family, 0) + 1
    finally:
        for handle in handles.values():
            handle.close()
    if not counts["rows"]:
        raise SystemExit("no row passed the checks")
    per_row.sort()
    report = {"scope": args.scope, "data": str(args.data), "data_sha256": file_sha256(args.data),
              **{name: str(path) for name, path in outputs.items()},
              **{f"{name}_sha256": file_sha256(staged[name]) for name in outputs},
              "block": args.block, "window": args.window, "matched_seed": args.seed, **counts, "families": families,
              "mark_shape": shape,
              "excluded_turns": excluded,
              "anchors_per_row": {"min": per_row[0], "median": per_row[len(per_row) // 2], "max": per_row[-1],
                                  "rows_above_256": sum(n > 256 for n in per_row)},
              "anchor_rule": "the last token of every stream step but the final one; the first step is the "
                             "prefill token, every later step one verify round"}
    for name, path in outputs.items():
        staged[name].replace(path)
    args.out.write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k not in ("scope", "anchor_rule")}), flush=True)
    return 0


def manifest(args):
    source = read_rows(args.input, appended=False)
    inputs = {row["id"]: row for row in source}
    rows = read_rows(args.data)
    problems, seen, success = [], set(), []
    if len(inputs) != len(source):
        problems.append(f"the input repeats {len(source) - len(inputs)} ids")
    for row in rows:
        if row["id"] in seen:
            problems.append(f"duplicate id {row['id']}")
        seen.add(row["id"])
        if row["id"] not in inputs:
            problems.append(f"id not in the input: {row['id']}")
            continue
        if row.get("status") != "success":
            continue
        asked = [m["content"] for m in inputs[row["id"]]["conversations"] if m["role"] == "user"]
        kept = [m["content"] for m in row["conversations"] if m["role"] == "user"]
        if kept != asked[:len(kept)] or not kept:
            problems.append(f"user turns differ from the input: {row['id']}")
        answers = [m for m in row["conversations"] if m["role"] == "assistant"]
        if len(answers) != len(row["turns"]) or any(not m["content"].strip() for m in answers):
            problems.append(f"turn records do not match the answers: {row['id']}")
        if not all(ended_properly(t["finish_reason"], t["stopped"], len(t["output_ids"]), t["budget"])
                   for t in row["turns"]):
            problems.append(f"a turn ends neither at a stop token nor at its budget: {row['id']}")
        success.append(row)
    absent = sorted(set(inputs) - seen)
    if absent:
        problems.append(f"{len(absent)} input ids have no row, first {absent[0]}")
    statuses = {}
    for row in rows:
        statuses[row.get("status")] = statuses.get(row.get("status"), 0) + 1
    families = {}
    for row in success:
        families[row["id"].split(":")[0]] = families.get(row["id"].split(":")[0], 0) + 1
    report = {"scope": args.scope, "input": str(args.input), "input_sha256": file_sha256(args.input),
              "data": str(args.data), "data_sha256": file_sha256(args.data),
              "inputs": len(inputs), "rows": len(rows), "statuses": statuses, "families": families,
              "missing": len(inputs) - len(seen & set(inputs)), **step_stats(success, args.block),
              "problems": problems[:50], "problem_count": len(problems)}
    args.out.write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k not in ("problems", "scope")}), flush=True)
    return 1 if problems else 0


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", choices=("generate", "audit", "manifest", "tokens"))
    parser.add_argument("--source", type=Path, help="ax-engine-sglang checkout (generate, audit)")
    parser.add_argument("--models", type=Path, required=True, help="directory with 27b-nvfp4 and 27b-dflash2")
    parser.add_argument("--input", type=Path, help="prompt rows (generate, manifest)")
    parser.add_argument("--data", type=Path, help="generated rows (audit, manifest)")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--draft", type=Path, help="drafter directory (default MODELS/27b-dflash2)")
    parser.add_argument("--gpus", type=int, nargs="+", default=[0])
    parser.add_argument("--slots", type=int, default=8, help="requests per server, as the profile was measured")
    parser.add_argument("--limit", type=int, help="generate: only the first N input rows")
    parser.add_argument("--window", type=int, default=2048, help="training window in tokens")
    parser.add_argument("--min-room", type=int, default=64, help="least window left for a turn to be asked")
    parser.add_argument("--max-new-tokens", type=int, default=1024)
    parser.add_argument("--context-length", type=int, default=4096)
    parser.add_argument("--kv-tokens", type=int, default=32768)
    parser.add_argument("--mem-fraction", type=float, default=0.90)
    parser.add_argument("--max-prefill-tokens", type=int,
                        help="server prefill budget; 1 admits one prompt per prefill batch")
    parser.add_argument("--port", type=int, default=31100)
    parser.add_argument("--log-dir", type=Path, help="server logs and launch records (default: beside --out)")
    parser.add_argument("--sample", type=int, default=200, help="audit: conversations to regenerate")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--audit-concurrency", type=int, default=1,
                        help="audit: requests at a time per server; 1 is the serialized reference")
    parser.add_argument("--block", type=int, default=8, help="manifest, tokens: served draft block")
    parser.add_argument("--out-uniform", type=Path, help="tokens: rows with every answer token marked 1")
    parser.add_argument("--out-realized", type=Path, help="tokens: the same rows with realized anchors marked 2")
    parser.add_argument("--out-matched", type=Path, help="tokens: the same rows with as many random marks")
    parser.add_argument("--scope", help="audit, manifest: device, target, and what the record does not show")
    args = parser.parse_args()
    args.log_dir = args.log_dir or args.out.parent / (args.out.stem + "-logs")
    if args.mode in ("generate", "audit") and not args.source:
        parser.error(f"{args.mode} needs --source")
    if args.mode in ("audit", "manifest", "tokens") and not (args.data and args.scope):
        parser.error(f"{args.mode} needs --data and --scope")
    if args.mode == "tokens" and not (args.out_uniform and args.out_realized and args.out_matched):
        parser.error("tokens needs --out-uniform, --out-realized and --out-matched")
    if args.mode in ("generate", "manifest") and not args.input:
        parser.error(f"{args.mode} needs --input")
    return {"generate": generate, "audit": audit, "manifest": manifest, "tokens": tokens}[args.mode](args)


if __name__ == "__main__":
    sys.exit(main())
