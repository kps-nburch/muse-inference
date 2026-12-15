# Contributing to muse-inference

## Testing Metal kernel dispatch

Use the same kernel-enabled `.pte` for both runs. `muse-inference serve` enables the worker’s built-in Helion attention kernels and the optimized linears included in the model. The worker falls back to ordinary MLX operations for unsupported hardware or shapes. No rebuild or re-export is needed to compare the paths.

For example, to test a solo model, run the default first:

```sh
muse-inference serve --model /path/to/model.pte --no-dflash
```

Stop the server, then start a fresh worker with ordinary linears and the same attention setting:

```sh
ET_MLX_ENABLE_HELION_LINEAR_KERNELS=0 muse-inference serve --model /path/to/model.pte --no-dflash
```

To test the attention fallback instead, set `ET_MLX_ENABLE_HELION_CACHE_KERNELS=0` and leave the linear override unset. Each variable is independent: unset or `1` enables the optimized path where available. Keep the model, inputs, and `--kv-storage` choice fixed across runs.

These developer overrides replace the former `helion_attention` and `device_optimized_linears` TOML keys and their `serve` flags. Remove those keys from older config files.
