# Static NEP calculation

This example performs a one-step, zero-time-step GPUMD calculation with the NEP model from `../nep_train/nep.txt` and writes forces to `dump.xyz`.

Run:

```bash
CUDA_VISIBLE_DEVICES=0 /path/to/gpumd
python3 check_force.py
```

`check_force.py` compares the GPUMD forces with the corresponding forces produced by the `nep` executable. The differences should be very small. The script also saves `force_difference.png`.
