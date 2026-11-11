# Netanel Nagar

Numerical correctness in ML and GPU software. Reporting and fixing numerical bugs that raise no error.

## Public work

| Date | Project | Link | What |
|---|---|---|---|
| 2026-11-11 | vllm-project/compressed-tensors | [#918 comment](https://github.com/vllm-project/compressed-tensors/issues/918#issuecomment-6796538426) | Comment on tritsystem's report: re-checked it on current main and posted a tested draft of one of the two proposed fixes. The bug: after conversion with `ignore=`, the ignored layers stay quantized but the quantization config is deleted, so loaders cannot read them correctly. A design question to the maintainers is open. |
| 2026-10-26 | pytorch/ao | [#5026](https://github.com/pytorch/ao/issues/5026) | Reported: `Int8Tensor` asymmetric activations subtract the zero-point correction after a bf16/fp16 cast (NaN/inf in fp16). |
| 2026-10-26 | huggingface/optimum-quanto | [#444](https://github.com/huggingface/optimum-quanto/issues/444) | Reported: fp16 models with quantized activations compute the scale product in fp16, and it underflows. |

Pull requests are added here when they open, and marked when they merge.

I use an AI coding assistant in this work. I review everything I post, and I am responsible for it.
