"""Are two files the same recording? Lag by cross-correlation, then correlation of aligned stretches.
python tools/sd_same.py <a> <b> [points seconds of a ...]"""
import os, subprocess, sys
import numpy as np
FF = os.environ.get('FFMPEG','ffmpeg')
SR = 8000
dec = lambda p: np.frombuffer(subprocess.run([FF, '-v', 'error', '-i', p, '-ac', '1', '-ar', str(SR), '-f', 'f32le', '-'], capture_output=True).stdout, np.float32).copy()
a, b = dec(sys.argv[1]), dec(sys.argv[2])
pts = [float(x) for x in sys.argv[3:]] or [30, 150, 300, 450, 600]
def lag_of(x, y):
    n = 1 << int(np.ceil(np.log2(len(x) + len(y))))
    c = np.fft.irfft(np.fft.rfft(x, n) * np.conj(np.fft.rfft(y, n)), n)
    k = int(np.argmax(c)); return k if k < n // 2 else k - n
for p in pts:
    s = int(p * SR); w = 20 * SR
    if s + w > len(a): continue
    x = a[s:s + w]
    lo = max(0, s - 120 * SR); y = b[lo: s + w + 120 * SR]
    k = lag_of(y, x)          # where x starts inside y
    z = y[k:k + w] if 0 <= k <= len(y) - w else None
    r = float(np.corrcoef(x, z)[0, 1]) if z is not None else float('nan')
    print(f'a@{p:.0f}s -> b@{(lo + k) / SR:.2f}s  corr={r:.3f}')
print('lengths', round(len(a) / SR, 1), round(len(b) / SR, 1))
