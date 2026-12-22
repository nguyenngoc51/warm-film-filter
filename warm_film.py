"""Warm film filter (nhìn ảnh phim ấm, đen nâng, highlight kem, grain nhẹ).
Dùng: python warm_film.py in.jpg [out.jpg] [--strength 1.0] [--no-grain]
Tạo LUT:  python warm_film.py --lut warm_film.cube
"""
import sys, numpy as np
from PIL import Image

BLACK  = np.array([0.075, 0.050, 0.030])   # đen nâng, ngả nâu đỏ
WHITE  = np.array([0.94, 0.90, 0.85])      # trắng bị chặn, màu kem
GAIN   = np.array([1.04, 1.00, 0.93])      # cân bằng trắng ấm
SAT    = 0.92
CONTRAST = 0.10                            # S-curve nhẹ
VIGNETTE = 0.22
GRAIN  = 0.035

def grade(a, strength=1.0):
    src = a
    x = np.clip(a * GAIN, 0, 1)
    l = x @ [.2126, .7152, .0722]
    # S-curve nhẹ trên luma
    c = l + CONTRAST * (l - 0.5) * (1 - np.abs(2*l - 1)) * 2
    x = x * (c / np.maximum(l, 1e-4))[..., None]
    # split-tone: bóng ấm đỏ cam, sáng kem
    l = np.clip(x @ [.2126, .7152, .0722], 0, 1)[..., None]
    x = x + (1 - l) ** 2 * np.array([0.020, 0.004, -0.008]) \
          + l ** 2 * np.array([0.010, 0.005, -0.010])
    # saturation
    g = (x @ [.2126, .7152, .0722])[..., None]
    x = g + (x - g) * SAT
    # lift black / cap white theo từng kênh
    x = np.clip(x, 0, 1)
    x = BLACK + x * (WHITE - BLACK)
    x = np.clip(x, 0, 1)
    return src + (x - src) * strength

def process(path, out, strength=1.0, grain=True):
    im = Image.open(path).convert("RGB")
    a = np.asarray(im).astype(np.float32) / 255
    x = grade(a, strength)
    h, w = x.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w]
    r = np.hypot((xx - w/2) / (w/2), (yy - h/2) / (h/2)) / 1.414
    x *= (1 - VIGNETTE * strength * r**2.2)[..., None]
    if grain:
        rng = np.random.default_rng(1)
        n = rng.normal(0, GRAIN * strength, (h, w, 1))
        lum = x.mean(2, keepdims=True)
        x += n * (1 - np.abs(lum - 0.5) * 1.2)
    Image.fromarray((np.clip(x, 0, 1) * 255 + .5).astype(np.uint8)).save(out, quality=95)

def write_cube(path, n=33):
    g = np.linspace(0, 1, n)
    b, gg, r = np.meshgrid(g, g, g, indexing="ij")   # r thay đổi nhanh nhất
    rgb = np.stack([r, gg, b], -1).reshape(-1, 3)
    out = np.clip(grade(rgb[None], 1.0)[0], 0, 1)
    with open(path, "w") as f:
        f.write(f'TITLE "Warm Film"\nLUT_3D_SIZE {n}\n')
        for p in out: f.write("%.6f %.6f %.6f\n" % tuple(p))

if __name__ == "__main__":
    A = sys.argv[1:]
    if A and A[0] == "--lut": write_cube(A[1]); sys.exit()
    s = float(A[A.index("--strength")+1]) if "--strength" in A else 1.0
    pos = [x for i, x in enumerate(A) if not x.startswith("--") and (i == 0 or A[i-1] != "--strength")]
    out = pos[1] if len(pos) > 1 else pos[0].rsplit(".", 1)[0] + "_film.jpg"
    process(pos[0], out, s, "--no-grain" not in A)
