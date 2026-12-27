"""Picture and path scores against the reference."""
import numpy as np
from skimage.metrics import structural_similarity


def score(x, ref):
    """PSNR over all frames against the reference's own range (no brightness refit), and mean SSIM."""
    span = float(ref.max() - ref.min())
    ssim = np.mean([structural_similarity(a, b, data_range=span) for a, b in zip(x, ref)])
    return dict(psnr=float(10 * np.log10(span ** 2 / ((x - ref) ** 2).mean())), ssim=float(ssim))


def path_error(path, motor):
    """RMS distance to the motor's record over the middle 80% of the scan and over all of it, after removing the offset."""
    d = path - np.c_[np.zeros(len(motor)), motor]
    rms = lambda e: float(np.sqrt(((e - e.mean(0)) ** 2).sum(1).mean()))
    n = len(d) // 10
    return dict(middle=rms(d[n:-n]), whole=rms(d))
