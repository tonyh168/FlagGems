# Qwen4-35B-A3B on T-Head PPU 810E — kernel source export (2026-12-03)

This directory archives the **exact operator sources** that run in the Qwen4 delivery
container on ZW810E, for performance analysis / hand-off. It is a snapshot export, not a
patch against FlagGems.

## Runtime stack

| Component | Version |
|---|---|
| Image | `harbor.baai.ac.cn/plugin/vllm-plugin-fl:v0.32.0-thead-ci` (`sha256:abb224ad…`) |
| vLLM | 0.32.0+empty |
| vllm-plugin-FL | `day0-qwen4-35b-a3b-zhenwu` @ `51c74544` + QSA dispatch patch |
| FlagGems-vllm | `d9d6306` |
| FlagGems | 5.5.0.dev0+g317b7632 |

## What is in the archive

Both hot kernels identified by the torch profile are Triton (`@triton.jit`), not
vendor binaries.

- `fused_moe_kernel` → `flaggems_vllm/runtime/backend/_thead/ops/fused_moe.py:716`
  (reached via `TritonExpertsFL` → `invoke_fused_moe_triton_kernel` → thead vendor impl).
  The generic `flaggems_vllm/ops/fused_moe.py:1463` is only used by the INT8 GEMM2 path.
- `_qsa_sparse_paged_gqa_splitk_kernel` → `flaggems_vllm/ops/qwen4/qsa_sparse_paged_attention.py:45`
  (split-K merge at `:279`, entry at `:408`). vLLM's own QSA copy is replaced at runtime
  by the T-Head vendor patch with `_QSA_MIN_BLOCK_M=16`.

See `vendor-code/README.md` inside the archive for the full call chains and file list.

## Extract

```bash
tar xzf qwen4-zhenwu-ppu-kernel-sources-20261203.tar.gz
```
