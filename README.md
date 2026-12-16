# Crop-row geometry recovery

Recover a projectively regularized family of crop-row centerlines from a near-nadir RGB UAV image.

**Input:** RGB image + nominal row spacing `lambda0` (pixels).  
**Output:** row lines (CSV) and an unsupervised score `S_M`.

## Install

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

Requires Python ≥ 3.10.

## Quick start (example images)

Three images from the paper (peanut, tomato, quinoa) are in `examples/images/`, with `lambda0` set in `examples/config.json`.

```bash
python -m crop_rows run --config examples/config.json
```

Results go under `examples/output/`. For each image see `final/overlay.png` and `final/rows_original.csv`.

## Run your own images

```bash
python -m crop_rows init-config --path my_config.json
```

Edit `my_config.json`:

- `run.input_dir` / `run.output_dir`
- `image.lambda0`, or per-file `lambda0` under `per_image`

Then:

```bash
python -m crop_rows run --config my_config.json
```

## Reference implementation

The reference implementation was written with assistance from Cursor, following the method in the accompanying paper. Outputs were checked against the experiments reported in the paper, and the code was tuned for parallel execution. The author is responsible for the released version.

## Citation

If you use this code, please cite the accompanying paper:

> Nagar, Y., & Chen, A. *Recovering Crop Row Geometry from Dense-Canopy UAV Imagery Using Unsupervised Periodic Pattern Fitting.*
