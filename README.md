# Netanel Nagar

**Silent numerical bugs in ML and GPU software**: the kind that return a wrong number instead of an error.

Reports go upstream with a minimal reproducer and, where the cause is clear, a suggested fix.

> [!NOTE]
> **How this work is done.** Claude, an AI coding agent, does most of the code reading, experiments and drafting. I choose the problems, approve every issue, comment and pull request before it is posted, and I am responsible for this work.

## Public work

| Date | Bug | Where | Contribution | Status |
|---|---|---|---|---|
| 2026-11-25 | **A scale wider than it looks.** With FP8 current scaling, one amax covers the whole tensor, so one token's FP8 value can depend on other tokens in the micro-batch, masked future tokens included | [NVIDIA/TransformerEngine #3248](https://github.com/NVIDIA/TransformerEngine/issues/3248#issuecomment-7158252543) | CPU emulation and code reading; a question on scope: expected behaviour, or a bug to track apart from [#3865](https://github.com/NVIDIA/TransformerEngine/pull/3865), which covers only the MXFP8 V-scale path? | Awaiting reply |
| 2026-11-22 | **fp16 overflow before a cancellation** (below) | [pytorch/ao #5035](https://github.com/pytorch/ao/pull/5035#issuecomment-7079363190) | Independent CUDA check (RTX 4090) of adityuhkapoor's fix, plus a regression test | Test now part of the PR ([e9c7addf18](https://github.com/pytorch/ao/pull/5035/commits/e9c7addf182751103622d3d7fe3e729cc9e88feb)); in review |
| 2026-11-11 | **Config lost in conversion.** Layers excluded with `ignore=` stay quantized, but their quantization config is deleted, so loaders cannot read them correctly | [vllm-project/compressed-tensors #918](https://github.com/vllm-project/compressed-tensors/issues/918#issuecomment-6796538426) | Re-check of tritsystem's report on current main, plus a tested draft of one proposed fix | Awaiting maintainers |
| 2026-10-26 | **fp16 overflow before a cancellation.** The int8 zero-point correction is subtracted after a cast to fp16, where both terms can exceed the fp16 range, so outputs become NaN/inf | [pytorch/ao #5026](https://github.com/pytorch/ao/issues/5026) | Report, reproducer and suggested fix | Open; fix in review in [#5035](https://github.com/pytorch/ao/pull/5035) |
| 2026-10-26 | **fp16 underflow in a scale product.** With quantized activations, the product of the two scales is computed in fp16 and underflows, giving lossy or all-zero output columns | [huggingface/optimum-quanto #444](https://github.com/huggingface/optimum-quanto/issues/444) | Report, reproducer and suggested fix | Open |

Pull requests are listed here when they open, and marked when they merge.

## Write-ups

- [A silent fp16 overflow in torchao's asymmetric int8 path](https://github.com/Nagarson/Nagarson/blob/main/writeups/2026-11-ao5026.md) (2026-11-26)
