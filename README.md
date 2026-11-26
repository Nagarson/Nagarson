<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/hero-dark.svg">
  <img src="assets/hero-light.svg" width="100%" alt="Netanel Nagar. Numerical correctness in ML and GPU software. Banner plot of the gap between neighbouring representable values in fp16 and bf16: fp16 is finer but ends at 65504, bf16 is coarser and keeps going.">
</picture>

**Silent numerical bugs in ML and GPU software**: the kind that return a wrong number instead of an error.

Each report goes upstream with a minimal reproducer and, where the cause is clear, a suggested fix.

<sub>The banner is not a measurement: it plots the gap between neighbouring values in the fp16 and bf16 formats themselves, computed exactly by <a href="assets/make_hero.py">assets/make_hero.py</a>. Across fp16's normal range, that gap is 8x smaller than in bf16, but fp16 stops at 65504, and the next step is inf. The first bug below sits on that edge.</sub>

## Reported

### fp16 overflow before a cancellation
**pytorch/ao** · [#5026](https://github.com/pytorch/ao/issues/5026) · **Open**, fix in review in [#5035](https://github.com/pytorch/ao/pull/5035)

The int8 zero-point correction is subtracted after a cast to fp16, where both terms can exceed the fp16 range, so outputs become NaN or inf and no error is raised.

- **Contribution:** report, reproducer and suggested fix (2026-10-26). Later, an [independent CUDA check](https://github.com/pytorch/ao/pull/5035#issuecomment-7079363190) of adityuhkapoor's fix, with a regression test (2026-11-22). The test is now part of the PR as [e9c7addf18](https://github.com/pytorch/ao/pull/5035/commits/e9c7addf182751103622d3d7fe3e729cc9e88feb).
- **Checked on:** CPU, on stable and nightly PyTorch (the report). One RTX 4090, the PR's base against its head of 2026-11-22 (the fix).
- **Write-up:** [A silent fp16 overflow in torchao's asymmetric int8 path](https://github.com/Nagarson/Nagarson/blob/main/writeups/2026-11-ao5026.md)

### fp16 underflow in a scale product
**huggingface/optimum-quanto** · [#444](https://github.com/huggingface/optimum-quanto/issues/444) · **Open**, marked stale by the repository's bot on 2026-11-26

With quantized activations, the product of the two scales is computed in fp16 and underflows, giving lossy or all-zero output columns.

- **Contribution:** report, reproducer and suggested fix (2026-10-26).
- **Checked on:** CPU, on stable and nightly PyTorch.

## Analysis on existing reports

### A scale wider than it looks
**NVIDIA/TransformerEngine** · [#3248 comment](https://github.com/NVIDIA/TransformerEngine/issues/3248#issuecomment-7158252543) · **Awaiting reply**

With FP8 current scaling, one amax covers the whole tensor, so one token's FP8 value can depend on other tokens in the micro-batch, masked future tokens included.

- **Contribution:** a comment on jeromeku's report (2026-11-25), with links to the code and docs, and a question on scope: expected behaviour, or a bug to track apart from [#3865](https://github.com/NVIDIA/TransformerEngine/pull/3865), which covers only the MXFP8 V-scale path?
- **Checked on:** a CPU emulation of both paths in the issue, and code reading. Not run on a GPU.

### Config lost in conversion
**vllm-project/compressed-tensors** · [#918 comment](https://github.com/vllm-project/compressed-tensors/issues/918#issuecomment-6796538426) · **Awaiting maintainers**

Layers excluded with `ignore=` stay quantized, but their quantization config is deleted, so loaders cannot read them correctly.

- **Contribution:** a re-check of tritsystem's report on current main (2026-11-11), and a tested draft of one proposed fix, posted in the comment.
- **Checked on:** CPU, with a tiny Llama config as in the issue's scripts.

## Write-ups

- [A silent fp16 overflow in torchao's asymmetric int8 path](https://github.com/Nagarson/Nagarson/blob/main/writeups/2026-11-ao5026.md) · 2026-11-26

## How this work is done

I choose the problems and direct the work, and I approve every issue, comment and pull request before it is posted. Claude, an AI coding agent, does most of the code reading, experiments and drafting.

<sub>Statuses are read from each upstream thread, last on 2026-11-26. Pull requests are listed here when they open, and marked when they merge.</sub>
