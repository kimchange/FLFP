"""Generate the noisy 81-view LF for Fig. 4(d) from gt.tiff. Run with CUDA."""
# Place gt.tiff in data/rattail/ next to settings.json.
# From the FLFP repository root, run `python data/rattail/generate_lf.py`.
import json
import math
import sys
from pathlib import Path

import numpy as np
import tifffile
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "autograd"))
from demo_measured import Projection

# OSA/ANSI Zernike coefficients for the wavefront (waves) and log intensity.
WAVEFRONT = [
    0.0, 0.0, 0.0, 0.12115963, 0.0,
    -0.29771692, -0.28682798, -0.65559685, 0.0061181067, 0.05515427,
    0.04646381, -0.1817565, 0.15583041, -0.51439494, 0.17150562,
    -0.07198105, 0.023491593, -0.21812388, 0.014210808, -0.02843087,
    -0.08034984, -0.014072749, 0.059708674, -0.049331035, -0.10258858,
    -0.052229833, 0.13770491, 0.081411846, -0.1898235, -0.039496724,
    -0.10252961, 0.0055624126, -0.01680158, 0.019552251, -0.00016129756,
    -0.030371718,
]
LOG_TRANSMITTANCE = [
    0.09544283, 0.0041354704, 0.02513935, 0.053333025, -0.09868662,
    0.09719302, -0.109012984, 0.0053163376, 0.0014211664, 0.0013199366,
    -0.016370576, -0.09390613, 0.07487396, -0.02495364, -0.015227339,
    -0.07265344, 0.0701859, -0.014882943, 0.0005224573, 0.002666605,
    -0.019555854, 0.0023410115, -0.0073930766, -0.024206923, 0.022641854,
    0.009320846, -0.07664349, -0.020109659, 0.0141708655, -0.020359362,
    0.0237601, -0.010369764, 0.0019745084, -0.004111568, 0.027130272,
]


@torch.no_grad()
def main():
    cfg = json.loads((HERE / "settings.json").read_text())
    gt = tifffile.imread(HERE / cfg["ground_truth"])
    # Zero-pad the lateral axes and crop 60 camera pixels per edge after projection.
    cfg.update(volume_size=2625, context_size=525, fft_size=3136)
    model = Projection(cfg, device="cuda")
    volume = torch.nn.functional.pad(torch.as_tensor(gt, dtype=torch.float32, device="cuda"), (300,) * 4)
    width = math.log(16.92)
    slit = volume.new_tensor([width, width, math.tan(math.radians(-12)) / 0.15])
    lf = model.predict(volume, volume.new_tensor(WAVEFRONT), volume.new_tensor(LOG_TRANSMITTANCE), slit)
    mu = (lf[:, 60:-60, 60:-60] * 0.0019283921529234362).clamp_min(0).cpu().numpy().astype(np.float64)

    rng = np.random.default_rng(20261214)
    gain, sigma = 1.7770998915135012, 20.679732017519406
    noisy = gain * rng.poisson(mu / gain) + sigma * rng.standard_normal(mu.shape)
    tifffile.imwrite(HERE / "lf_simulated.tiff", np.rint(noisy).clip(0, 65535).astype(np.uint16),
                     imagej=True, metadata={"axes": "ZYX"}, compression="zlib")


if __name__ == "__main__":
    main()
