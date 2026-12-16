# Bowsprit

Training a faster drafter for Gemma 4 tool calls.

## Background

Large models generate one token at a time, which is slow. **Speculative decoding** speeds this up: a small drafter guesses the next few tokens, and the big model checks all of them in a single step. Every accepted guess is a token you didn't wait for, and the output is identical to what the big model would have produced alone.

Google ships official drafters for Gemma 4 (the `-assistant` checkpoints). They aren't separate models. They're small multi-token-prediction heads that reuse the big model's internal state and KV cache, and vLLM can already serve them.

## The idea

Agents spend a lot of time emitting short, structured JSON tool calls. That output is very predictable, so a drafter trained on it should get more guesses accepted per step, which makes responses faster.

We take Google's Gemma 4 12B drafter and fine-tune it on tool calls using two methods:

- **Plain fine-tuning (SFT / distillation):** train on the big model's outputs. Cheap and simple.
- **[Draft-OPD](https://arxiv.org/abs/2605.29343):** on-policy training that focuses on the exact positions where the big model rejected the drafter's guess.

## What we compare

All runs use vLLM at batch size 1 on a single A100-80GB, evaluated on tool schemas the drafter never saw during training.

| | Setup | Role |
|---|---|---|
| A | Gemma 4 12B alone | No-speedup baseline |
| B | 12B + official drafter | The thing to beat |
| C | 12B + drafter trained with plain fine-tuning | Cheap alternative |
| D | 12B + drafter trained with Draft-OPD | Main bet |

C and D get the same GPU budget. If D doesn't clearly beat C, the simpler method is enough, and we'll report that.

## What counts as a win

| Measure (vs. official drafter) | Target |
|---|---|
| Tokens accepted per step | ≥ 15% more |
| Time per output token | ≥ 10% lower |
| End-to-end latency, prompt already cached | ≥ 10% lower |
| Output fidelity | Matches the big model alone at least as often as B |
| Draft-OPD vs plain fine-tuning | ≥ 3% more tokens accepted per step |

On short outputs, much of the request time goes to processing the prompt, which the drafter doesn't speed up. So uncached end-to-end latency is reported but not used as a headline claim.

## Approach

The work runs as a series of cheap checks, and each one has to pass before more compute is spent:

1. **Does the official drafter help at all?** Measure A vs B. If speculative decoding barely helps here, or the drafter's guesses are already almost always accepted, training can't do much.
2. **Can a re-exported drafter load back into vLLM unchanged?** If it can't, we have no way to serve what we train.
3. **Does a quick fine-tune move the number?** If a small run gives less than 7% more tokens accepted per step, Draft-OPD is unlikely to reach 15%.

If the project stops early, we still publish the measurements: where the time goes in batch-1 speculative decoding on Gemma 4, and why training didn't help.

## What's new here

The method isn't new, and "domain fine-tuning helps" is the expected result. What we add is a careful, public measurement:

- how much a trained drafter helps on tool calls specifically, broken down by JSON token type
- whether on-policy training beats plain fine-tuning at equal compute on a drafter that shares the big model's KV cache
- where the time actually goes in a single batch-1 request
