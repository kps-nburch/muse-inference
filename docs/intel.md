# Intel Arc / Battlemage GPUs (Level Zero / Catalyst-ZE)

`muse-inference` does not ship a built-in Intel GPU wheel today. This guide describes the optional `--intel-ze` CLI adapter, which delegates serving on Intel Xe2 GPUs (tested on Intel Arc Pro B70, `bmg-g31`, 32 GiB) to the Apache-2.0 [Annul Catalyst-ZE](https://github.com/Kith-Precision-Services/annul) Level Zero runtime using **Meta's official checkpoint shapes** converted directly to OCP `MXFP4` (`E2M1 + E8M0`) on CPU.

No custom quantization formats or pre-converted third-party weights are required: users pack Meta's official Hugging Face BF16 safetensors (`Muse-Glimmer-1.5-30B` and optional `Muse-Glimmer-1.5-30B-assistant`) once on CPU in under a minute, then serve on 1 GPU (`PP1`) or pipeline-parallel across 2+ GPUs (`PP2`, `PP3`, ...).

## Prerequisites

- Linux x86-64 with the `xe` kernel driver and Intel Level Zero loader (`libze_loader`).
- Intel Graphics Compiler (`ocloc`, tested with IGC `2.43.9`) to compile the Catalyst-ZE OpenCL C kernel module offline for `bmg-g31`.
- A C++20 compiler and CMake to build `annul_muse_serve` from the pinned Apache-2.0 commit of `https://github.com/Kith-Precision-Services/annul.git` (`main`, commit `1c5402520afbf2d416a9f29c8d8cdf13bcd296ad`, recorded in `ANNUL_PIN_COMMIT` in `python/src/muse_inference/intel_ze.py`).

## Build and compile the Xe2 OCP MXFP4 kernels

1. Clone and build `annul_muse_serve` with Catalyst-ZE enabled (follow the repository's CMake instructions).
2. Compile the Xe2 kernel bundle offline with `ocloc` (verify `grf_count <= 128` and zero register spills across all six `k_muse_mxfp4_*` kernels):

```sh
ocloc compile \
  -file <annul-src>/keel/src/ze/muse_ze_kernels.cl \
  -device bmg-g31 \
  -options "-cl-std=CL3.0 -cl-intel-greater-than-4GB-buffer-required -I <annul-src>/keel/src/ze" \
  -output <build-dir>/muse_bmg_g31
```

For `-device bmg-g31 -output <build-dir>/muse_bmg_g31`, `ocloc` writes `<build-dir>/muse_bmg_g31_bmg.bin`.

All six native Xe2 OCP `MXFP4` kernels (`gemv_m1_q8`, `mlp_gu_swiglu_m1_q8`, `wmma16_int8`, `wmma32_int8`, `wmma64_int8`, and `wmma128x64_int8`) compile on `bmg-g31` with `grf_count: 128`, `simd_size: 16`, and zero register spills/private memory. `wmma16_int8` and `wmma32_int8` use coalesced 4-lane cacheline bursts and zero-workgroup-barrier K-split `DPAS.s8 k32`, matching FP32 reference within 1 ULP (`max_rel <= 3e-6`).

## Convert official Meta BF16 safetensors to OCP MXFP4

Pack Meta's official Hugging Face BF16 checkpoint (and optional DFlash-2 assistant) directly on CPU. On a dual-socket Xeon server this finishes in ~52 s, producing a `15.1 GiB` `muse_target.amuse` and an optional `1.5 GiB` `assistant/muse_dflash2.amuse`:

```sh
annul_muse_serve \
  --model <hf-muse-glimmer-1.5-30b-dir> \
  --pack-mxfp4 <mxfp4-out-dir> \
  --assistant <hf-muse-glimmer-1.5-30b-assistant-dir>
```

## Serve on 1, 2, or 3 Intel Arc Pro B70 GPUs

The `--intel-ze` flag discovers Intel display/compute GPUs (`vendor=0x8086`, PCI class `0x0300`/`0x0380`) in sysfs order, sets `ZE_ENABLE_PCI_ID_DEVICE_ORDER=1`, and defaults to linear DFlash-2 verification (`--dflash-tree-nodes 0 --verify-bucket 0 --no-coupled-gumbel`), which outperforms `tree_nodes=16` on `MXFP4` (`43.7–72.6 tok/s` vs `13.5 tok/s`). Pass `--intel-kv-quant tq4` to enable 4-bit TurboQuant (`TQ4`) KV quantization, expanding KV pool capacity ~4×. Pass `--dflash-n-draft 15` to match the 15-token draft width used in the benchmarks below.

```sh
# 1× Intel Arc Pro B70 (PP1, fp16 KV default)
muse-inference serve \
  --intel-ze \
  --intel-pp 1 \
  --dflash-n-draft 15 \
  --intel-binary <path-to-annul_muse_serve> \
  --intel-zebin <path-to-muse_bmg_g31_bmg.bin> \
  --model <mxfp4-out-dir> \
  --host 127.0.0.1 --port 8000

# 2× Intel Arc Pro B70 (PP2, 26+26 layers, TQ4 KV cache)
muse-inference serve \
  --intel-ze \
  --intel-pp 2 \
  --dflash-n-draft 15 \
  --intel-kv-quant tq4 \
  --intel-binary <path-to-annul_muse_serve> \
  --intel-zebin <path-to-muse_bmg_g31_bmg.bin> \
  --model <mxfp4-out-dir> \
  --host 127.0.0.1 --port 8000

# 3× Intel Arc Pro B70 (PP3, balanced 18+17+17; pass --intel-layers 18,18,16 for tail DFlash-2 headroom)
muse-inference serve \
  --intel-ze \
  --intel-pp 3 \
  --intel-layers 18,18,16 \
  --dflash-n-draft 15 \
  --intel-kv-quant tq4 \
  --intel-binary <path-to-annul_muse_serve> \
  --intel-zebin <path-to-muse_bmg_g31_bmg.bin> \
  --model <mxfp4-out-dir> \
  --host 127.0.0.1 --port 8000
```

## Measured Intel Arc Pro B70 benchmarks

All Catalyst-ZE measurements below ran live against Meta's official Muse-Glimmer-1.5-30B checkpoint packed to OCP `MXFP4` with `graphs=on` (except the `1× B70 (PP1) dflash15 tree=16, CG (fp16, no-graph)` row); `PP1`/`PP2` ran at `150W PL1 / 165W PL2 (tau=1ms)` per GPU and `PP3` ran at `175W PL1 / 190W PL2 (tau=1ms)` per GPU.

### Baseline comparison (`1× Intel Arc Pro B70`)

Prior `llama.cpp` runs used `native-int4` (`Q4_K`):

| Backend | Mode | Prefill (tok/s) | Decode (tok/s) | Notes |
|---|---|---|---|---|
| `llama.cpp` Vulkan | plain `fp16` | `330` | `28.2` | Stable |
| `llama.cpp` Vulkan | `dflash15` `fp16` | `239` | `16.94` | Stable |
| `llama.cpp` Vulkan | `dflash15` `q4_1` | `236` | `21.23` | Stable |
| `llama.cpp` SYCL | plain `fp16` | — | — | SIGSEGV on startup |
| `llama.cpp` SYCL | plain `fp16` / `q4_1` | `425` | `34.1` | Returned HTTP 500 after initial run |
| `llama.cpp` SYCL | `dflash15` `q4_1` | TTFT `48.5 s` | `20.31` | Returned HTTP 500 after initial run |

### Catalyst-ZE OCP `MXFP4` scaling (`PP1`, `PP2`, `PP3`)

| Config | `code` tg (tok/s) | `arch` tg (tok/s) | Prefill `362 / 1357 / 2679` (tok/s) | Aggregate `B=1 / 2 / 4 / 8 / 16 / 32` (tok/s) | KV pool tokens | Tool call |
|---|---|---|---|---|---|---|
| `1× B70 (PP1)` plain `fp16` (v1) | `25.87` | `25.81` | `346.67 / 441.63 / 459.36` | `24.64 / 25.90 / 49.97 / 92.06 / — / —` | `892,023` | PASS |
| `1× B70 (PP1)` plain `fp16` (v2 K-split) | `25.63` | `25.50` | `347.55 / 443.19 / 462.65` | `24.39 / 32.72 / 61.99 / 114.07 / — / —` | `892,023` | PASS |
| `1× B70 (PP1)` `dflash15` tree=16, CG (`fp16`, no-graph) | `13.51` | `13.29` | `421.05 / 458.14 / 464.49` | `14.28 / 23.75 / 61.34 / 112.61 / 178.94 / —` | `648,244` | PASS |
| `1× B70 (PP1)` linear `dflash15` `fp16` | **`43.73`** | **`33.92`** | `421.61 / 464.85 / 469.52` | `41.25 / 32.58 / 61.62 / 113.46 / 180.15 / —` | `648,244` | PASS |
| `1× B70 (PP1)` linear `dflash15` `tq4` | **`57.42`** | **`37.89`** | `419.33 / 459.79 / 463.75` | `59.35 / 32.58 / 61.68 / 113.67 / 179.49 / —` | `2,807,310` | PASS |
| `2× B70 (PP2, 26+26)` plain `fp16` | `28.58` | `28.54` | `371.14 / 629.72 / 748.35` | `27.28 / 44.22 / 60.12 / 111.91 / 199.42 / —` | `2,976,098` | PASS |
| `2× B70 (PP2, 26+26)` linear `dflash15` `fp16` | **`47.80`** | **`34.83`** | `420.62 / 652.56 / 766.46` | `47.40 / 43.77 / 59.71 / 111.21 / 198.17 / —` | `2,523,365` | PASS |
| `2× B70 (PP2, 26+26)` linear `dflash15` `tq4` | **`72.60`** | **`40.34`** | `417.79 / 643.98 / 752.55` | `49.40 / 43.52 / 59.25 / 110.38 / 196.74 / —` | `9,426,556` | PASS |
| `3× B70 (PP3, 18+18+16)` plain `fp16` | `27.83` | `27.79` | `366.49 / 741.37 / 941.73` | `26.49 / 37.94 / 65.86 / 94.92 / 132.17 / —` | `4,839,283` | PASS |
| `3× B70 (PP3, 18+18+16)` linear `dflash15` `fp16` | **`43.80`** | **`35.74`** | `415.16 / 760.53 / 964.99` | `53.95 / 38.00 / 64.87 / 93.47 / 130.57 / —` | `4,634,200` | PASS |
| `3× B70 (PP3, 18+18+16)` linear `dflash15` `tq4` | **`55.57`** | **`36.86`** | `414.47 / 754.34 / 862.87` | `44.77 / 38.11 / 64.93 / 93.37 / 129.91 / 166.90` | **`17,482,041`** | PASS |

- Moving `wmma16_int8` from uncoalesced row-strided loads (v1) to coalesced zero-WG-barrier K-split `DPAS.s8 k32` (v2) lifted concurrent throughput by **+24–26%** (`B=2: 25.90 → 32.72`, `B=4: 49.97 → 61.99`, `B=8: 92.06 → 114.07 tok/s`).
- `PP1` and `PP2` ran at `150W PL1 / 165W PL2 (tau=1ms)` per GPU with `--slots 16` (`effective_max_active_decode=16`). `PP3` ran at `175W PL1 / 190W PL2 (tau=1ms)` per GPU with `--slots 32` (`effective_max_active_decode=4`, which accounts for the lower `B=8/16` aggregate vs `PP2` while still scaling to `166.90 tok/s` at `B=32`).
- Across `PP1 → PP2 → PP3`, 2,679-token prefill scaled **`469.52 → 766.46 → 964.99 tok/s` (`2.06×`)**, and `TQ4` KV pool capacity scaled **`2,807,310 → 9,426,556 → 17,482,041` tokens (`6.2×`)** with zero GPU faults across the entire `PP3` sweep.
- All 11 `PP1`/`PP2`/`PP3` runs passed tool-call verification (`get_weather`). Across all eight `PP1` and `PP2` runs plus `PP3` plain/`fp16` linear `dflash15`, prefill hashes matched identically (`362t=9f72b1f9bb7a`, `1357t=4bc0512cf93f`, `2679t=8ccd16970b0d`), and `PP2` linear `dflash15` `fp16` matched `PP1` plain `fp16` v2 bit-for-bit on both `code` (`7d32775e8d65`) and `arch` (`043772b4f740`). Multi-turn codeword recall passed within the 192-token budget on `PP2` linear `dflash15` `tq4`, `PP3` plain `fp16`, and `PP3` linear `dflash15` `fp16`.

## Notes and limitations

- `intel_ze.py` pins `Kith-Precision-Services/annul` `main` at commit `1c5402520afbf2d416a9f29c8d8cdf13bcd296ad` (PR #183).
- Tree verification with `--dflash-tree-nodes 16` and coupled Gumbel-Max currently drops acceptance on `MXFP4` (observed `13.51 tok/s`); `--intel-ze` therefore defaults to linear DFlash-2 (`--dflash-tree-nodes 0 --verify-bucket 0 --no-coupled-gumbel`).
- If a host has a wedged/dropped PCI device whose config-space vendor ID reads `0xFFFF`, Annul's `resolve_pci_bdf_to_ze_ordinal` (`keel/include/kps/keel/muse_pp_ipc.hpp`) skips it so Level Zero ordinal mapping stays aligned with live cards.
