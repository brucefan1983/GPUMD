# Molecular dynamics of silicon

The `replicate 3 3 3` command in `run.in` expands the eight-atom cell in `model.xyz` to 216 atoms.
GPUMD runs 10,000 NVT steps (10 ps) at 300 K using the [silicon NEP model](../../potentials/nep/Si_2022_NEP4_3body.txt) and a Langevin thermostat.

```bash
CUDA_VISIBLE_DEVICES=0 /path/to/gpumd
python3 plot_thermo.py
```

GPUMD writes `thermo.out` every 10 steps. The script plots the temperature from the last run in `thermo.png`.
