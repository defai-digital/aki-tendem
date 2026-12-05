# Validation of the downloaded prepacked checkpoint

Use the published v0.3.9 checkpoint and the documented clean engine build. Verify the final download and replay the independent 48 requests, each capped at 96 output tokens. These are four topics translated across twelve languages. Run direct, prepacked, prepacked and direct, reversing request order on the second pass. Require exactly the archived 4,374-token greedy stream and the v0.3.8 startup-packed per-request counts for proposals, acceptances and verifier rounds. Report both fresh rates, a paired interval by language and a descriptive interval resampling the four topics. Compare throughput only within these four launches. Summarize instrumented draft and verifier time to identify the next runtime target. No new artifact or tuning selection uses these prompts.

## Published checkpoint results

All four launches reproduced the same 4,374 frozen tokens. Both prepacked launches accepted 1,537 proposals out of 2,775 and used 2,798 verification rounds. Every request matched the v0.3.8 startup-packed acceptance schedule. Direct reached **50.68 tokens/s** (50.65 and 50.71 by launch). The downloaded v0.3.9 model reached **46.27 tokens/s** (46.16 and 46.39). The change against direct was **−8.70%**, with a language-stratified paired 95% interval of −9.66% to −7.77%. All four topics favored direct. Resampling whole topics gave a descriptive interval of −11.24% to −6.86%.

Recorded verification took 79.79 and 79.39 seconds, about 84.2% of the two prepacked launches’ summed request times. Drafting took 5.53 and 5.51 seconds, about 5.8%. The remaining time includes prefill and other request work. This panel supports using direct decoding on the tested M2 Ultra for this workload. [Raw launches, protocol and summary](https://github.com/defai-digital/ax-tendem/releases/download/v0.3.9/qwen4-35b-v039-downloaded-checkpoint-holdout.tar.gz)

## How much could switching whole requests recover?

We compared direct and prepacked native MTP on each request in the archived v0.3.9 launches. The hypothetical ceiling picks the faster whole request after seeing both times, independently on each pass. The repeat comparison picks the faster route on the other pass for that exact prompt. Both assume that either route is already loaded and switching is free. Gains are based on summed times for the same output tokens.

| Panel | Native faster on both passes | Always native vs direct | Hypothetical ceiling vs direct | Repeat choice vs direct |
| --- | ---: | ---: | ---: | ---: |
| Short confirmation | 9/12 | +3.43% | +3.46% | +3.33% |
| Short multilingual | 5/12 | −1.85% | +1.05% | +0.96% |
| Longer multilingual | 0/48 | −8.70% | 0.00% | 0.00% |

Direct finished sooner on **all 48 longer requests on both passes**. Even a whole-request selector given each measured time in advance would select direct every time on that panel. Improving the native route there requires changing the work within a request. The short results come from the existing selection panel and do not establish a routing rule for new prompts. [Short-panel measurements](https://github.com/defai-digital/ax-tendem/releases/download/v0.3.9/qwen4-35b-native-mtp-384-affine8-measurements.tar.gz) · [48-request measurements](https://github.com/defai-digital/ax-tendem/releases/download/v0.3.9/qwen4-35b-v039-downloaded-checkpoint-holdout.tar.gz)

In each longer-panel pass, 1,537 accepted rounds averaged 30.71–30.92 ms of verification each and 1,238 rejected rounds averaged 25.67–25.72 ms. The 23 rounds with no proposal took 0.415–0.416 seconds of target verification in total, about 0.44% of request time. They still require the target to produce a token. The large remaining cost is spread across ordinary proposal rounds.
