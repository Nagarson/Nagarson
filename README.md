# Netanel Nagar

Numerical correctness in ML and GPU software. Reporting and fixing numerical bugs that raise no error.

## Write-ups

- [A silent fp16 overflow in torchao's asymmetric int8 path](https://github.com/Nagarson/Nagarson/blob/main/writeups/2026-11-ao5026.md): pytorch/ao#5026, and the fix in review, #5035.

## Public work

| Date | Project | Link | What |
|---|---|---|---|
| 2026-11-25 | NVIDIA/TransformerEngine | [#3248 comment](https://github.com/NVIDIA/TransformerEngine/issues/3248#issuecomment-7158252543) | Claude's note, from a CPU emulation and the TE code and docs: #3865 covers only the MXFP8 V-scale path of #3248. The note asks whether the tensorwise current-scaling path is in scope, or should be tracked separately or documented as expected. |
| 2026-11-22 | pytorch/ao | [#5035 comment](https://github.com/pytorch/ao/pull/5035#issuecomment-7079363190) | Independent CUDA check (RTX 4090), run by Claude, of adityuhkapoor's fix for #5026. The regression test proposed in that comment is now part of the PR ([e9c7addf18](https://github.com/pytorch/ao/pull/5035/commits/e9c7addf182751103622d3d7fe3e729cc9e88feb)). In review. |
| 2026-11-11 | vllm-project/compressed-tensors | [#918 comment](https://github.com/vllm-project/compressed-tensors/issues/918#issuecomment-6796538426) | Comment on tritsystem's report: re-checked it on current main and posted a tested draft of one of the two proposed fixes. The bug: after conversion with `ignore=`, the ignored layers stay quantized but the quantization config is deleted, so loaders cannot read them correctly. A design question to the maintainers is open. |
| 2026-10-26 | pytorch/ao | [#5026](https://github.com/pytorch/ao/issues/5026) | Reported: `Int8Tensor` asymmetric activations subtract the zero-point correction after a bf16/fp16 cast (NaN/inf in fp16). |
| 2026-10-26 | huggingface/optimum-quanto | [#444](https://github.com/huggingface/optimum-quanto/issues/444) | Reported: fp16 models with quantized activations compute the scale product in fp16, and it underflows. |

Pull requests are added here when they open, and marked when they merge.

I use an AI coding assistant in this work. I review everything I post, and I am responsible for it.
