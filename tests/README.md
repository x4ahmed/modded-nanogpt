# Record #461 on one RTX 5090 (branch rtx-461)

CPU (laptop or login node, no GPU, no Triton):

```bash
python -m unittest discover -s tests -p 'test_rtx461_port.py' -v
```

GPU smoke, inside a one-RTX-5090 allocation with the training venv active (warmup over every transition, one trial,
two full updates, full validation, memory headroom):

```bash
python tests/check_rtx5090.py --seed 999
```

Pass line: `RTX5090_CHECK status=pass updates=2 final_val_loss=...`. The log is `logs/check-rtx5090-*.txt`.
Then `RTX_PREFLIGHT=1 bash run_rtx.sh` checks memory at the real validation length (262,144 tokens).
