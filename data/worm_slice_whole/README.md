# Worm slice (Fig. 5)

Download the [full-field worm-slice data and reconstruction code](https://drive.google.com/drive/folders/1HUYdHzYcUklokr2qKHnRp65XyDKawDf1?usp=sharing).
Keep `lf.tiff`, `settings.json` and `reconstruct.py` in the same folder.
Install CUDA-enabled PyTorch, NumPy, SciPy and tifffile, then run

```bash
python reconstruct.py
```

The script reconstructs and blends the full field in `outputs/`.
Rerun the same command to resume from completed patches.
Allow about 190 GB of free disk space for the full run.
