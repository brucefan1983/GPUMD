# Static NEP calculation

`model.xyz` contains the last structure in `../nep_train/train.xyz`. GPUMD computes its forces using `../nep_train/nep.txt`.

```bash
CUDA_VISIBLE_DEVICES=0 /path/to/gpumd
python3 check_force.py
```

`check_force.py` compares the forces in `dump.xyz` with the predictions in `../nep_train/force_train.out` and saves `force_difference.png`.
