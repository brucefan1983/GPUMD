# Static qNEP calculation

`model.xyz` contains the last structure in `../qnep_train/train.xyz`. GPUMD computes its forces using `../qnep_train/nep.txt`.

```bash
/path/to/gpumd
python3 check_force.py
```

`check_force.py` compares the forces in `dump.xyz` with the predictions in `../qnep_train/force_train.out` and saves `force_difference.png`.
