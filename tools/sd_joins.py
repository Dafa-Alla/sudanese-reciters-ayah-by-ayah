"""Ayat with no pause between them are heard as one: a boundary whose longest quiet run (within ±0.4 s of the cut) is
shorter than 300 ms joins the two. Writes sd/joins/<rid>.json {sura: [ayah k joined to k+1]}.
  sd_joins.py <W> rid ..."""
import sys, json, os, subprocess
import numpy as np
W = sys.argv[1]
FF = os.environ.get('FFMPEG','ffmpeg')
SR = 16000
MIN = 300
os.makedirs(f'{W}/sd/joins', exist_ok=True)
for rid in sys.argv[2:]:
    out, sizes = {}, []
    for s in range(1, 115):
        d = json.load(open(f'{W}/sd/cuts/{rid}/{s:03}.json', encoding='utf8')); sp = d['spans']
        x = np.frombuffer(subprocess.run([FF, '-v', 'error', '-i', f'{W}/sd/src/{rid}/{s:03}.mp3', '-ac', '1', '-ar', str(SR), '-f', 'f32le', '-'], capture_output=True).stdout, np.float32)
        n = len(x) // 160
        e = np.convolve(10 * np.log10((x[:n * 160].reshape(n, 160) ** 2).mean(1) + 1e-10), np.ones(3) / 3, 'same') - d['floor_db']
        ks = [k for k in sp if k != 'bas']
        js = []
        for a, b in zip(ks, ks[1:]):
            c = int(sp[a][1] * 100)
            # A pause is where the voice falls to the floor, or 18 dB under the reciter's own level about it: an echo
            # fills a pause without making it less of one.
            near = e[max(0, c - 200):c + 200]
            loud = float(np.percentile(near, 80)) if len(near) else 99.0
            q = e[max(0, c - 40):c + 40] < max(6.0, loud - 18)
            run = best = 0
            for v in q:
                run = run + 1 if v else 0; best = max(best, run)
            if best * 10 < MIN:
                js.append(int(a))
        if js:
            out[s] = js
    json.dump(out, open(f'{W}/sd/joins/{rid}.json', 'w'), indent=0)
    for s, js in out.items():
        k = 0
        while k < len(js):
            e2 = k
            while e2 + 1 < len(js) and js[e2 + 1] == js[e2] + 1: e2 += 1
            sizes.append(e2 - k + 2); k = e2 + 1
    from collections import Counter
    print(rid, 'joins', sum(map(len, out.values())), 'groups', len(sizes), sorted(Counter(sizes).items()), 'suras', len(out), flush=True)
