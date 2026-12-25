# Model files (v0.1.0)

Weights for the car flood-level model, stored with Git LFS. Code is on the `main` branch.
Download them with `python -m floodlevel.download` (add `--train` for the PyTorch checkpoint).

Test macro-F1: 0.788 on 505 car crops. Not usable for motorbikes. Do not use the output to decide whether a road is safe.

Trained on STURM-FloodDepth Flooded Cars (Notarangelo, 2025), CC BY 4.0, https://doi.org/10.5281/zenodo.14833532
