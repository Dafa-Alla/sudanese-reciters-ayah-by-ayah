"""Seam rule for 'connected' boundaries (unresolved, no silence between two ayat): the end of the first ayah
(its last letter with its vowel, madd or ghunna) stays whole in its own file; the cut goes just before the
first letter of the next ayah.

From the local letter alignment (sd_align t1 = the first ayah's last letter, t2 = the next ayah's first letter)
and the loudness every 10 ms of the original sura audio:
  new cut   the quietest 10 ms (smoothed over 30 ms) in the last 150 ms before t2, never earlier than 20 ms
            after t1
  verdict   ok      the current cut is already there (within 10 ms)
            move    the cut moves to the new place (--apply)
            listen  the letter alignment is unsure (< 0.5) or squeezes the two letters (< 30 ms apart): the
                    letter times themselves may be wrong; the cut moves by the rule all the same

  python tools/sd_seam.py <workDir> <rid> [--apply]   -> sd/review/<rid>_seams.md (+ new cuts in sd/cuts with --apply)
"""
import json, os, subprocess, sys
import numpy as np

W, RID = sys.argv[1], sys.argv[2]
APPLY = '--apply' in sys.argv
FF = os.environ.get('FFMPEG','ffmpeg')
SR = 16000
DIP, SIDE = 4.0, 8          # dB, frames of 10 ms


def env_of(path, a, b):
    x = np.frombuffer(subprocess.run([FF, '-v', 'error', '-ss', f'{a:.3f}', '-t', f'{b - a:.3f}', '-i', path, '-ac', '1', '-ar', str(SR), '-f', 'f32le', '-'],
                                     capture_output=True).stdout, np.float32)
    n = len(x) // 160
    e = 10 * np.log10((x[:n * 160].reshape(n, 160) ** 2).mean(1) + 1e-10)
    return np.convolve(e, np.ones(3) / 3, mode='same')


def dip_at(e, i):
    lo, hi = max(0, i - SIDE), min(len(e), i + SIDE + 1)
    return float(min(e[lo:i + 1].max(), e[i:hi].max()) - e[i])     # quieter than BOTH sides


rows, moved = [], {}
for s in range(1, 115):
    cj = f'{W}/sd/cuts/{RID}/{s:03}.json'
    d = json.load(open(cj, encoding='utf8'))
    ok = {r['at'] for r in d.get('repairs', []) if r['status'] in ('confirmed', 'repaired')}
    for b in d['bounds']:
        if b.get('kind') != 'connected' or b['at'] in ok:
            continue
        ka, kb = b['at'].split('|')
        c = d['spans'][ka][1]
        t1, t2 = min(b['t1'], b['t2']), max(b['t1'], b['t2'])
        a0 = min(c, t1) - 0.3
        e = env_of(f'{W}/sd/src/{RID}/{s:03}.mp3', a0, max(c, t2) + 0.3)
        fi = lambda t: int(round((t - a0) * 100))
        ic = min(fi(c), len(e) - 1)
        here = dip_at(e, ic)
        lo, hi = max(fi(t1) + 2, fi(t2) - 15), min(len(e) - 1, fi(t2) - 1)
        if hi >= lo:
            best_i = lo + int(np.argmin(e[lo:hi + 1][::-1]) * -1 + (hi - lo))   # quietest, the later one on a tie
            best = float(e[best_i] - e[ic])
        else:
            best_i, best = ic, 0.0
        why = []
        if hi < lo: why.append('letters < 30 ms apart: no room between them')
        if b['score'] < 0.5: why.append(f"letter alignment unsure ({b['score']})")
        moves = abs(best_i - ic) > 1
        verdict = 'listen' if why else ('move' if moves else 'ok')
        new = round(a0 + best_i / 100, 2)
        rows.append({'sura': s, 'at': b['at'], 'verdict': verdict, 'cut': c, 'new': new if moves else c,
                     'dip_db': round(here, 1), 'best_dip_db': round(best, 1), 'gap_ms': round((t2 - t1) * 1000), 'why': '; '.join(why)})
        if moves:
            moved.setdefault(s, []).append((ka, kb, new))
    if APPLY and s in moved:
        for ka, kb, new in moved[s]:
            d.setdefault('seams', []).append({'at': f'{ka}|{kb}', 'was': d['spans'][ka][1], 'now': new})
            d['spans'][ka][1] = new; d['spans'][kb][0] = new
        json.dump(d, open(cj, 'w', encoding='utf8'), ensure_ascii=False, indent=0)

from collections import Counter
n = Counter(r['verdict'] for r in rows)
L = [f'# {RID}: connected cuts, where they fall ({len(rows)})', '',
     f"- ok {n['ok']}: already just before the next ayah's first letter",
     f"- move {n['move']}: moved to just before the next ayah's first letter" + ('' if APPLY else ' (not applied)'),
     f"- listen {n['listen']}: the letter times there are unsure (moved by the rule too)", '',
     '| sura | boundary | verdict | cut s | new s | dip dB at cut | new vs old dB | letters gap ms | reason |', '|---|---|---|---|---|---|---|---|---|']
L += [f"| {r['sura']} | {r['at']} | {r['verdict']} | {r['cut']} | {r['new']} | {r['dip_db']} | {r['best_dip_db']} | {r['gap_ms']} | {r['why']} |"
      for r in sorted(rows, key=lambda r: ({'listen': 0, 'move': 1, 'ok': 2}[r['verdict']], r['sura']))]
os.makedirs(f'{W}/sd/review', exist_ok=True)
open(f'{W}/sd/review/{RID}_seams.md', 'w', encoding='utf8').write('\n'.join(L) + '\n')
print(RID, 'seams', len(rows), dict(n), 'moved suras' if APPLY else 'would move in suras', ' '.join(map(str, sorted(moved))))
