import numpy as np, time, sys
from PIL import Image
from harness import *
from scenes import *

amount, samples = 0.5, 16
if len(sys.argv) > 1: amount = float(sys.argv[1])
print(f"amount={amount} samples={samples}")
for name, fn in SCENES.items():
    f0, vec, ref, mask = fn(amount)
    old = render_old(f0, vec, amount, samples)
    new = render_new(f0, vec, amount, samples)
    # error on the whole frame, and on a band around the moving things
    print(f"{name:16s} PSNR vs true blur  sharp={psnr(f0, ref):5.1f}  old={psnr(old, ref):5.1f}  new={psnr(new, ref):5.1f}")
    row = np.concatenate([f0, old, new, ref], 1)
    save(row, f"out_{name}.png")
