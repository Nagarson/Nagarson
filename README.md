<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/hero-dark.gif">
    <img src="assets/hero-light.gif" width="100%" alt="Nagarson — conceptual iridescent liquid-metal sculpture in continuous motion.">
  </picture>
</p>

# Netanel Nagar

**Silent numerical bugs in ML and GPU software** — Reporting numerical bugs in ML and GPU software that raise no error,
with reproducers and proposed fixes.

[Original investigations](#01--original-investigations) · [Technical analysis](#02--technical-analysis) · [Write-ups](#03--technical-write-ups) · [Transparency](#05--research-transparency)

---

## 01 / Original investigations

### FP8 scale changed for a module that did not run

**NVIDIA / Transformer Engine** · [PR #3966](https://github.com/NVIDIA/TransformerEngine/pull/3966) · **Merged** into main on 2026-12-01, closing [#3965](https://github.com/NVIDIA/TransformerEngine/issues/3965)

In FP8 delayed scaling, when the current amax was zero (a module that did not run that step), the unfused update (`NVTE_UNFUSED_FP8_UPDATE=1`, or a callable recipe algorithm) rotated the amax history and, with `max`, recomputed the scale from older entries. The default fused update keeps both, as the docs describe.

- **Contribution:** report and fix (2026-11-30). The merged change is the fix's code; a maintainer removed its new test and a code comment before merging.
- **Checked on:** one RTX 4090, TE 2.21.0 from PyPI: the report's comparison, and the PR's test without and with the fix (the patch applied to the installed package).

### FP16 overflow before cancellation

**PyTorch / AO** · [#5026](https://github.com/pytorch/ao/issues/5026) · **Open**, fix in review in [#5035](https://github.com/pytorch/ao/pull/5035)

The INT8 zero-point correction is subtracted after a cast to FP16, where both terms can exceed the FP16 range, so outputs become NaN or inf without raising an error.

- **Contribution:** report, reproducer and suggested fix (2026-10-26). Later, an [independent CUDA check](https://github.com/pytorch/ao/pull/5035#issuecomment-7079363190) of adityuhkapoor's fix, with a regression test (2026-11-22). The test is now part of the PR as [e9c7addf18](https://github.com/pytorch/ao/pull/5035/commits/e9c7addf182751103622d3d7fe3e729cc9e88feb).
- **Checked on:** CPU, on stable and nightly PyTorch (the report). One RTX 4090, the PR's base against its head of 2026-11-22 (the fix).
- **Write-up:** [A silent fp16 overflow in torchao's asymmetric int8 path](writeups/2026-11-ao5026.md).

### FP16 underflow in a scale product

**Hugging Face / Optimum Quanto** · [#444](https://github.com/huggingface/optimum-quanto/issues/444) · **Closed** by its author as not planned on 2026-11-29 (the library is in maintenance mode); not fixed

With quantized activations, the product of the two scales is computed in FP16 and underflows, giving lossy or all-zero output columns.

- **Contribution:** report, reproducer and suggested fix (2026-10-26).
- **Checked on:** CPU, on stable and nightly PyTorch.

---

## 02 / Technical analysis

Analysis of existing upstream reports, and fixes for them.

### NemotronH experts not merged on load

**NVIDIA NeMo / Automodel** · [PR #4985](https://github.com/NVIDIA-NeMo/Automodel/pull/4985) · **Open**, revised on 2026-11-30 after review; a second review that day found nothing to change; not merged yet

With `force_hf: true`, a Hugging Face NemotronH MoE checkpoint is loaded without merging its per-expert tensors into the grouped expert parameters. On current main the load fails with an error; in the build used in the report, the routed experts stayed at random init with no error.

- **Contribution:** a fix with new tests (2026-11-29, revised 2026-11-30) for thejoecrabtree's report [#4357](https://github.com/NVIDIA-NeMo/Automodel/issues/4357), which found the cause and proposed this change. The revision follows HuiyingLi's [review](https://github.com/NVIDIA-NeMo/Automodel/pull/4985#pullrequestreview-6104536087): it takes the approach proposed there and adds that review's test and test changes.
- **Checked on:** CPU, with the PR's tests. Not run on the report's 30B checkpoint.

### BatchNorm settings reset to defaults

**PyTorch / AO** · [PR #5173](https://github.com/pytorch/ao/pull/5173) · **Open**, awaiting review

In PT2E quantization, a BatchNorm's custom `eps` and `momentum` are replaced with the defaults in QAT prepare and convert and on train/eval switches, with no warning.

- **Contribution:** a fix with new tests (2026-11-29) for PhilCuriosity's report [#4107](https://github.com/pytorch/ao/issues/4107). Its train/eval part takes the approach of NoiceHax's [#4758](https://github.com/pytorch/ao/pull/4758) and is close to amanyagami's [#4790](https://github.com/pytorch/ao/pull/4790), two open pull requests that the PR credits.
- **Checked on:** CPU, with the PR's repro and tests. Not run on a GPU.

### A scale wider than it looks

**NVIDIA / Transformer Engine** · [#3248 comment](https://github.com/NVIDIA/TransformerEngine/issues/3248#issuecomment-7158252543) · **Awaiting reply**

With FP8 current scaling, one amax covers the whole tensor, so one token's FP8 value can depend on other tokens in the micro-batch, masked future tokens included.

- **Contribution:** a comment on jeromeku's report (2026-11-25), with links to the code and docs, and a question on scope: expected behaviour, or a bug to track apart from [#3865](https://github.com/NVIDIA/TransformerEngine/pull/3865), which covers only the MXFP8 V-scale path?
- **Checked on:** a CPU emulation of both paths in the issue, and code reading. Not run on a GPU.
- **Docs PR:** [#3961](https://github.com/NVIDIA/TransformerEngine/pull/3961) (2026-11-30), a short paragraph on what one amax covers. **Closed** by a maintainer the same day, not merged: it did not clarify much; the team will first look into how it handles token leaks under quantization and has not yet decided how the docs will cover it.

### Configuration lost in conversion

**vLLM / Compressed Tensors** · [#918 comment](https://github.com/vllm-project/compressed-tensors/issues/918#issuecomment-6796538426) · **Awaiting maintainers**

Layers excluded with `ignore=` stay quantized, but their quantization config is deleted, so loaders cannot read them correctly.

- **Contribution:** a re-check of tritsystem's report on current main (2026-11-11), and a tested draft of one proposed fix, posted in the comment.
- **Checked on:** CPU, with a tiny Llama config as in the issue's scripts.

---

## 03 / Technical write-ups

- [A silent fp16 overflow in torchao's asymmetric int8 path](writeups/2026-11-ao5026.md) · 2026-11-26

## 04 / Numerical foundations

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/hero-dark.svg">
  <img src="assets/hero-light.svg" width="100%" alt="Mathematical plot comparing the spacing of neighbouring representable values in FP16 and BF16.">
</picture>

<sub>This plot is not a measurement: it plots the gap between neighbouring values in the FP16 and BF16 formats themselves, computed by <a href="assets/make_hero.py">assets/make_hero.py</a>. Across FP16's normal range, that gap is 8x smaller than in BF16, but FP16 stops at 65504. The FP16 overflow above sits near that boundary.</sub>

---

## 05 / Research transparency

**Investigate → Reproduce → Verify → Report**

I choose the problems and direct the work, and I approve every issue, comment and pull request before it is posted. Claude, an AI coding agent, does most of the code reading, experiments and drafting.

CPU emulation, GPU execution and code reading are identified separately in each investigation. Original reports and analysis of existing reports are presented separately.

<sub>Statuses checked on 2026-12-01. Pull requests are listed when they open and marked when they merge. The animated hero is conceptual artwork, not experimental data. Static alternatives: <a href="assets/hero-light-static.png">light</a> / <a href="assets/hero-dark-static.png">dark</a>.</sub>
