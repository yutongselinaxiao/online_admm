# Online ADMM

Install the CPU dependencies for the grouped-penalty experiments with Python
3.10 or later.

```bash
python -m pip install -r requirements.txt
```

Run a small held-out comparison with separate tuning and evaluation seeds.

```bash
python experiments/quadratic_grouped_rho_heldout.py \
  --m 16 --n 6 --train-seeds 0:1 --test-seeds 100:101 \
  --max-iters 6 --outdir /tmp/grouped-rho-smoke
```

Use the defaults shown by `--help` for the full comparison. The output
directory contains per-run results and a summary for each problem case.
