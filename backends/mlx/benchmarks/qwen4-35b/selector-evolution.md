# Qwen4 width-16 selector experiment

Keep the released affine readout, 16 candidates, 7 slots and singleton verifier fixed on M2 Ultra. Fit 256 gains on the rows of the existing hidden projection. Only this BF16 tensor may change. Every verified decision whose correct token is in the candidate set enters the fit. A covered rejection receives twice the weight of an accepted proposal, normalized within each prompt. Use the existing bounded optimizer (gains between 0.6 and 1.4 and penalty 1). The training recipe is fixed before reading validation or test outcomes.

Use the 48 training and 12 validation requests from `mlp-calibration.json`. Collect new traces from the released affine-8 drafter on both splits. Report covered decisions, recovered and lost choices, and unweighted-by-outcome conditional loss for each split. A first rejection supplies one label. Suffixes past that rejection have no label. Fixed-path replay estimates local choice changes. It cannot predict the number of live verification rounds.

Test once on the 12 newly authored coding, arithmetic, multilingual and single-tool prompts in `selector-evolution-panel.json` (SHA-256 `85d27957e216b1d9bf57fcbf8b4a8adcedde46d969be61a8f07100bb826a2926`). Each request has a 64-token cap and natural stopping. Use four resident routes (direct, public DFlash2, released width 16 and fitted width 16) with the existing four-pass Williams square. Compare all token streams to direct. Record live rounds, throughput, domain-stratified paired prompt-bootstrap intervals and the existing terminal-number or exact-JSON scores. Advance only with fewer verification rounds, exact outputs, and a positive 95% lower throughput bound over the released selector. Default eligibility also requires the separate platform qualification in the [development plan](evolution-protocol.md).

## Reproduce on MLX

Use the engine, target, affine8 student and public drafter from the [width screen](evolution-protocol.md#reproduction). The capture binary needs the selector and projection trace patches from that setup. The fitted model keeps exactly the released width-16 configuration. The additional patch binds its new tensor digest at build time only for that configuration. The four-lane binary loads each specified checkpoint explicitly and reports an error if it cannot load one.

```sh
study="$BENCH/fit_evolution_selector.py"
"$SF_PY" "$study" capture --engine "$RELEASE/qwen4_selector_panel" \
  --target "$TARGET" --base "$BASE" --output selector-capture
"$SF_PY" "$study" fit --capture selector-capture --output selector-fitted \
  --target "$TARGET" --base "$BASE"
git -C "$ENGINE" apply "$BENCH/fitted-affine16.patch"
export AX_TENDEM_QWEN4_FITTED_AFFINE16_SHA="$(shasum -a 256 selector-fitted/model.safetensors | cut -d' ' -f1)"
(cd "$ENGINE" && cargo build --release --locked -p ax-engine-mlx \
  --bin qwen4_four_lane --bin qwen4_selector_panel)
"$SF_PY" "$study" benchmark --engine "$RELEASE/qwen4_four_lane" \
  --target "$TARGET" --base "$BASE" --public "$PARENT" \
  --fitted selector-fitted --output selector-test
"$SF_PY" "$study" audit --engine "$RELEASE/qwen4_selector_panel" \
  --target "$TARGET" --base "$BASE" --fitted selector-fitted --output selector-audit
```

The separate validation audit loads the exported weights. It compares choices at common round starts and slots on equal target token streams. The candidate IDs, unary scores and target token must agree before comparing choices. Report both the decisions shared between trajectories and the complete verification counts for each route.

## Training size and rejection weight

Compare four FP32 fits with 48 or 96 training requests and covered-miss weights of 1 or 2. Freeze the width, optimizer, penalty, token limit and within-prompt normalization. The additional 48 requests follow the original training collection and include 16 each from code, math and chat. The two evaluation sets have 12 requests each, with four per domain. The first is the previous validation split. The second uses separate prompts from the same collection, reserved for this comparison. Check all tokenized requests for overlap, including the previous 12-question timing panel. Use the original verifier's reached rows, and check its labels against the emitted stream before training.

An arm advances to a live timing experiment only when it recovers more choices than it loses and lowers conditional negative log likelihood on **both** evaluation sets relative to the released selector. If multiple arms qualify, choose the largest minimum net recovery across the two splits, then the lower sum of conditional losses. Results from this small screen describe the four fixed fits on these prompts.

Use the **same selector binary** and released affine-8 checkpoint for both captures. The first command below uses the existing capture command for the original 48/12 split. Each output requires a new path.

```sh
"$SF_PY" "$BENCH/fit_evolution_selector.py" capture --engine "$RELEASE/qwen4_selector_panel" \
  --target "$TARGET" --base "$BASE" --output ablation-original
"$SF_PY" "$BENCH/selector_ablation.py" capture --engine "$RELEASE/qwen4_selector_panel" \
  --target "$TARGET" --base "$BASE" --output ablation-extra
"$SF_PY" "$BENCH/selector_ablation.py" compare --capture ablation-original --extra ablation-extra \
  --target "$TARGET" --base "$BASE" --output ablation-results.json
```

## Audit of changed choices

Replay the 96-request equal-weight fit and record every changed top-16 choice in the 12-request confirmation set. Record both candidates, the target, slot, unary ranks and the score margin before and after the update. Include changes where both proposals miss. Refit the two disjoint halves of the training collection separately, using the same loss and penalty, and report their choices on every change from the full fit. Agreement between halves is a descriptive measure of sensitivity to training examples.

Repeat the same audit on the existing 36 requests from `ranked-head-holdout.json`, with the same 56-token cap as training and confirmation. This panel was previously used for readout research and is disjoint from the selector fitting and evaluation requests. All comparisons use reached decisions on the released drafter's paths. Each recovery or loss describes one local choice.

```sh
"$SF_PY" "$BENCH/selector_switches.py" capture --engine "$RELEASE/qwen4_selector_panel" \
  --target "$TARGET" --base "$BASE" --output switch-replication
"$SF_PY" "$BENCH/selector_switches.py" analyze --original ablation-original --extra ablation-extra \
  --replication switch-replication --target "$TARGET" --base "$BASE" --output switch-results.json
```

## Sampling by target score gap

Freeze both fits to the same 96 training requests, per-prompt weights, bounded projection, penalty 1 and width 16. For each prompt sample half the accepted decisions and half the covered misses, rounding each count up. Both arms use exactly the same accepted examples. The control draws misses uniformly without replacement. The other arm uses the same shuffled order but takes covered misses with a released proposal-to-gold score gap strictly above 1 first. Both arms have identical row counts per prompt and identical counts of accepted and missed rows. Repeat with seeds 17, 29 and 43.

Evaluate on all covered rows of the earlier 36-prompt replication set and a new 24-prompt panel with six each from coding, math, chat and multilingual prompts. Cap requests at 56 tokens. For every arm report recoveries, losses, conditional loss and recoveries in the above-1 subset. Advance enriched sampling to live evaluation only if on each panel its median across the three paired seeds shows (a) more net correct choices than the sampled control, (b) positive net choices over the released selector and (c) at least one recovered above-1 miss. The seeds measure dependence on sampling a fixed training collection. They are not independent test panels.

```sh
"$SF_PY" "$BENCH/selector_gap.py" capture --engine "$RELEASE/qwen4_selector_panel" \
  --target "$TARGET" --base "$BASE" --output gap-fresh
"$SF_PY" "$BENCH/selector_gap.py" compare --target "$TARGET" --base "$BASE" \
  --original ablation-original --extra ablation-extra --replication switch-replication \
  --fresh gap-fresh --output gap-results.json
```

## Context-conditioned channel gains

Fit one context-conditioned selector and a matched static selector using every covered decision on the same 96 training requests. Keep the released readout, 16 candidates, verified prefixes and per-prompt loss weights fixed. Center the 256-dimensional predecessor-weighted transition vectors using the training distribution, project onto the first eight training principal components, divide by their training standard deviations and apply tanh. Condition the 256 gains on these eight values with one linear layer and constrain each gain update to ±0.4 with tanh. Train from zero by prompt-weighted conditional cross-entropy with the existing penalty of one on the mean squared gain update. Use 65 LBFGS iterations with strong Wolfe line search for both models. The static arm uses the existing 256-parameter solver. The conditioned arm has 2,304 parameters. Also score the same fitted parameters with the eight inputs set to zero to isolate the contribution of the varying context.

Score the previous 36- and 24-request panels plus 16 newly authored requests at the same 56-token cap. Advance the conditioned fit to live qualification only if on **each** panel it recovers at least one originally missed gold token with score gap above one, has positive net recoveries against released, exceeds the static and zero-context arms on net recoveries, and reduces loss relative to released. Count all recovered and lost decisions on the unchanged verifier paths. Only a separate live measurement can establish throughput.

After the screen, run a separate diagnostic using only the original 96 training prompts. Hold out every fourth prompt in turn (24 per fold), refit the PCA basis from the other 72 and compare the static selector with conditioned fits at penalty 1 and 10. Use all four validation folds exactly once at each setting. Keep these training-only diagnostics separate from the frozen three-panel decision.

```sh
"$SF_PY" "$BENCH/selector_conditioned.py" capture --engine "$RELEASE/qwen4_selector_panel" \
  --target "$TARGET" --base "$BASE" --output conditioned-new
"$SF_PY" "$BENCH/selector_conditioned.py" compare --target "$TARGET" --base "$BASE" \
  --original ablation-original --extra ablation-extra --replication switch-replication \
  --fresh gap-fresh --new conditioned-new --output conditioned-results.json
```

## Independent-source training learning curve

Freeze the rank-eight context-conditioned selector, static control, optimizer, penalty 1, released top 16 and 56-token cap. Add 96 requests from three separately pinned collections (32 per source): Python problems from Magicoder-OSS-Instruct, MATH_AnsAug queries from MetaMathQA, and context-free brainstorming or creative-writing instructions from Dolly-15k. Only prompt fields are used. The original training mix contains MBPP, GSM8K and UltraChat. The source manifest pins row positions, revisions and text hashes. Exact tokenized requests must be disjoint across train and evaluation.

Compare original 96, independent 96, mixed 96 (first 48 from each), 144 (original 96 plus first 48 independent), and 192 (all of both). Fit PCA from scratch using only each arm's training rows. The primary size comparison is nested mixed 96 versus mixed 192, keeping the source proportions constant. Retain the three earlier evaluation panels for diagnostics and score a new 24-prompt confirmation set once after fitting all arms. Advance the 192 fit to live qualification only if it passes the existing conditioned-selector gate on all four panels and has more net correct choices than the matched mixed-96 fit on the new panel. Also report domain-level and per-prompt paired differences there. Use these fixed-path outcomes to evaluate the tested learning curve.

As a supplementary QA control, train the 192-prompt arm once more with the PCA mean and projection fixed to those learned from mixed 96. Compare this fit with both nested arms to isolate the contribution of refitting the basis. The promotion decision uses the original five-arm protocol above.

Use files from the manifest revisions under their original filenames. The reader accepts either the complete file or its first 4 MiB and checks both the prefix and every selected prompt. Reuse the five prior captures and the same trace binary as the context-conditioned screen.

```sh
mkdir -p scale-sources
jq -r '.[] | [.repository, .revision, .file] | @tsv' "$BENCH/selector-scale-sources.json" |
  while read -r repo revision file; do
    curl -fL --range 0-4194303 "https://huggingface.co/datasets/$repo/resolve/$revision/$file" \
      -o "scale-sources/$file" || exit 1
  done
"$SF_PY" "$BENCH/selector_scale.py" capture --engine "$RELEASE/qwen4_selector_panel" \
  --target "$TARGET" --base "$BASE" --sources scale-sources --output scale-capture
"$SF_PY" "$BENCH/selector_scale.py" compare --target "$TARGET" --base "$BASE" \
  --original ablation-original --extra ablation-extra --replication switch-replication \
  --fresh gap-fresh --new conditioned-new --sources scale-sources --scale scale-capture \
  --output scale-results.json
```

## Compare first rejections with the public full head

On the 24-prompt selector-scale holdout, capture the public DFlash2 drafter using the same target, executable, tokenizer, and token limit as the released affine readout. Compare gold-token ranks at the same request, round-start output position and verified slot. Verify equal emitted token streams, gold IDs and predecessor-weighted selector transitions at the common positions. Count all released outside-32 misses and report how many have a matching public row. On matched rows, divide those misses into public ranks 1–16, 17–32, and outside 32. Report the number of unmatched positions in each direction. This diagnostic reuses observed prompts and does not qualify a model for deployment.

```sh
"$SF_PY" "$BENCH/selector_head_audit.py" capture --base "$BASE" --target "$TARGET" \
  --engine "$RELEASE/qwen4_selector_panel" --public "$PARENT" --output public-head-capture
"$SF_PY" "$BENCH/selector_head_audit.py" compare --base "$BASE" --target "$TARGET" \
  --scale scale-capture --stock public-head-capture --output head-audit-results.json
```

## Multilingual continuation nominations

Fit a small next-token table from the 72 pinned direct target continuations in the multilingual training split. The table uses generated tokens only. For each one- or two-token suffix, retain at most two successors observed in at least two different training requests, ordered by distinct-request support, then occurrences, then token ID. Prefer the two-token key, falling back to one token only when that key has no eligible successor. Share the table across languages.

Replay every verified slot on the released path. Query the table using only the preceding generated tokens available from the anchor and earlier accepted draft slots. Insert suggestions immediately after the first 14 unary candidates, keeping the first occurrence of each token and preserving the resulting order through rank 32. At each slot, compare against the original list and a frequency control that inserts the same number of training-wide frequent successors at the same position. The control inherits the contextual arm's abstentions. Measure membership at 16 and 32, recoveries, displaced gold tokens, and previously accepted proposals displaced from the top 16.

Use the six multilingual requests from the selector-scale holdout for diagnosis and the 24 separate prompts in `nomination-prompts.json` for confirmation (two per language, 56-token cap). Freeze all settings before the new capture. Advance to measuring selector scores for the added candidates only if both panels show positive net coverage at both cutoffs, the contextual fit exceeds the frequency control at both cutoffs on confirmation, and every originally accepted proposal stays within the top 16 on both panels. Report per-prompt and per-language results. These recall measurements do not establish live acceptance, latency, or throughput.

Reproduce the training labels using the direct text-only panel binary with timing and tracing disabled. The fit checks the pinned token-stream digest. Capture and compare use the same released model and binary as the selector-scale holdout.

```sh
jq -c '[.cases[].request]' "$BENCH/multilingual-train.json" |
  "$RELEASE/qwen4_selector_panel" "$TARGET" > multilingual-direct.jsonl
"$SF_PY" "$BENCH/continuation_nomination.py" capture --target "$TARGET" --base "$BASE" \
  --engine "$RELEASE/qwen4_selector_panel" --output nomination-capture
"$SF_PY" "$BENCH/continuation_nomination.py" compare --target "$TARGET" --base "$BASE" \
  --answers multilingual-direct.jsonl --scale scale-capture --capture nomination-capture \
  --output nomination-results.json
```

## State-conditioned multilingual nomination

Fit a linear readout on the same 72 multilingual training requests, tracing the released drafter and checking that all target outputs equal the pinned direct continuations. Use every reached verified label, including labels outside the released top 32. Predict its unit-normalized 256-dimensional successor codebook row from the unit-normalized predecessor-weighted transition already available to the selector. Give each prompt equal weight. Center features and labels with their training means and fit ridge regression in FP64 with penalty 1/256 on the squared coefficients. At inference, use FP32 cosine-ranking scores against the ordinary tokenizer vocabulary. Nominate the two highest scoring IDs (ties by lower token ID). Insert after rank 14 as in the preceding screen; retain the released selector.

Score the same 24 previous multilingual confirmation prompts as a diagnostic and 12 separate prompts in `state-nomination-prompts.json` as confirmation. Compare against the released list, a constant mean-label predictor and the same ridge fit after circularly shifting labels one position within each training request. Use identical compute and candidate insertion for both fitted heads. Advance only when the matched-state fit has positive net coverage at 16 and 32 on both panels, exceeds both controls on both cutoffs on the new 12 and displaces no originally accepted proposal from the top 16 on either panel. Report recovered tokens unseen among training labels and full-path coverage counts. This screen measures candidate generation on fixed trajectories.

For diagnostics, also replay the fitted readouts on their training positions and record how often proposed IDs were absent from the original top 32. A zero-norm codebook row has similarity zero. Special and padding IDs can provide training labels but only the tokenizer's 248,044 ordinary IDs can be nominated. Stable ties prefer the lower ID.

```sh
"$SF_PY" "$BENCH/state_nomination.py" capture --target "$TARGET" --base "$BASE" \
  --engine "$RELEASE/qwen4_selector_panel" --output state-capture
"$SF_PY" "$BENCH/state_nomination.py" compare --target "$TARGET" --base "$BASE" \
  --answers multilingual-direct.jsonl --prior nomination-capture --capture state-capture \
  --output state-results.json
```

## Why did state-based nominations miss the shortlist boundary?

Freeze the existing state-to-codebook fit, its shifted-label and constant controls, and its original two nominations on the previously scored 24- and 12-prompt panels. On each ordinary verified token originally outside width 16 or 32, compare its fitted cosine score with the fitted score of the token occupying that exact released rank. Count strict wins, ties and losses and compute the verified token's rank in the complete ordinary vocabulary with the original lower-ID tie rule. Report unscorable special IDs separately. Count how often the verified token was one of the actual two nominations. Tabulate fixed-insertion recoveries and displacements and an optimistic ceiling that retains every original correct membership while admitting any nominated gold.

For a deployable admission rule, test the frozen two nominees against the original candidates using released unary logits on the same draft hidden states. Keep the best K of the original K and the two nominees independently for K=16 and K=32. Keep incumbents on equal scores. Validate captured states and replayed unary scores against the original trace. Compare with the previous fixed insertion on each panel, including how often an accepted token is displaced. These panels have already been observed. This is a diagnostic on fixed paths. A new held-out live benchmark would be required to claim a speed gain.

As a follow-up to the full-vocabulary rank diagnostic, restrict alternative IDs to released unary ranks K+1 through 128 within the same shared readout pool. Protect ranks 1 through K−2. Use the frozen cosine readout to choose the last two positions from the two incumbents and the ordinary challengers. Keep incumbents on ties, then prefer lower challenger IDs. Abstain if either incumbent is special. Compare matched, shifted and constant readouts independently at each width. Count gold coverage in the top 128 to bound the available improvement. Evaluate this exploratory rule once on the same previously observed panels. Seek independent validation only if the matched arm gains coverage and protects all originally accepted tokens at both widths on both panels.

The feature capture uses the same pinned selector binary with the feature, selector and projection trace flags. The reader retains draft hidden states as BF16 and hashes the original selector and verifier events per prompt. Before scoring, require identical trace hashes, output IDs and counters to the earlier 24 and 12 individual runs. Rebuild the affine8 coarse readout and rerank its seven 1,024-item nominations using BF16 dot products. Check every reached top-32 ID and the first 16 logged unary scores. Use the same 7 × 7,168 output geometry when scoring the alternative IDs, and require its incumbent scores to equal the reconstructed readout through rank 32. A smaller matrix changed some BF16 scores on M2 Ultra.

```sh
"$SF_PY" "$BENCH/nomination_boundary.py" capture --target "$TARGET" --base "$BASE" \
  --engine "$RELEASE/qwen4_selector_panel" --output boundary-hidden
"$SF_PY" "$BENCH/nomination_boundary.py" compare --target "$TARGET" --base "$BASE" \
  --answers multilingual-direct.jsonl --capture state-capture --prior nomination-capture \
  --hidden boundary-hidden --output boundary-results.json
```

## Pairwise training at the width-16 boundary

Keep the released first 14 unary candidates. Consider the remaining 18 candidates from ranks 15–32 for the two final positions. Use the released BF16 unary score plus a bounded residual. Split the 2,048 draft hidden channels into 32 contiguous groups. Each feature sums the products of the group's FP32 hidden values and the corresponding candidate's target output-head row. Fit one shared gain per group, bounded to ±0.4 by tanh, initialized to zero. Train only on reached positions where the verified ID is one of those 18 candidates. Minimize the mean softplus of each competing score minus the verified score over the 17 competing IDs. Give each eligible training prompt equal total weight, and add the mean squared gain with coefficient one. Use LBFGS, at most 65 iterations and strong Wolfe line search. Keep the original order on score ties. Retain both incumbents when either is a special ID and exclude special challengers.

Use the existing 72 multilingual training requests, the prior 24 and 12 for diagnosis, and the twelve new requests in `pairwise-boundary-prompts.json` once for confirmation. Record the released selector and verified output in each case. Compare with an identical fit that uses the previous reached slot's hidden vector, rolled within each training prompt, with unchanged candidate rows, unary scores and labels. Evaluate both learned sets of gains using the real hidden state. Count recoveries, losses and displacement of accepted proposals at width 16 over all reached positions. Advance to live measurement only for positive net recoveries and zero accepted displacements on each panel, and a higher net than the shifted-training control on the new prompts. These comparisons measure membership on fixed paths.

The comparison checks the hidden capture against the stored selector and verifier event hashes, full output IDs and counters, including a separate ordinary trace of the fresh requests. Reconstruct rank-32 candidate IDs and compare the first 16 scores against each reached slot's original unary scores before using its hidden vector. Use the same binary, target and released affine drafter as the state-nomination experiment.

```sh
"$SF_PY" "$BENCH/pairwise_boundary.py" capture --target "$TARGET" --base "$BASE" \
  --engine "$RELEASE/qwen4_selector_panel" --output pairwise-hidden
"$SF_PY" "$BENCH/pairwise_boundary.py" trace --target "$TARGET" --base "$BASE" \
  --engine "$RELEASE/qwen4_selector_panel" --output pairwise-fresh
"$SF_PY" "$BENCH/pairwise_boundary.py" compare --target "$TARGET" --base "$BASE" \
  --hidden pairwise-hidden --fresh-trace pairwise-fresh --state-capture state-capture \
  --prior-capture nomination-capture --output pairwise-results.json
```
