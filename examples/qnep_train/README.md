# qNEP training

This example trains a PbTe qNEP (`model qnep3`) potential on `train.xyz` for 10,000 generations.

```bash
/path/to/nep
python3 plot_results.py
```

Run `/path/to/nep` again to continue from `nep.restart` for another 10,000 generations.

The main outputs are `nep.txt`, `nep.restart`, `loss.out`, and the training-set prediction files. `plot_results.py` writes `energy_parity.png`, `force_parity.png`, and `training_history.png`.
