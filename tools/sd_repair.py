"""Second opinion on every doubtful boundary: the reading of a different model decides between real silences.

  venv/Scripts/python.exe tools/sd_repair.py <workDir> <rid> [sura ...]

Doubtful = flagged by sd_align (connected / ambiguous / shallow / extra / order / align_failed) or by the checks
(edge sound, start/end not read as the text, a neighbour's letters). For each, the candidates are the quietest
point of every measured silence (>= 120 ms) within 3.5 s of the current cut, and the current cut itself.
For each candidate the second model (tarteel whisper) reads the last 8 s before it and the first 8 s after it:
  A end_ok   the ayah before ends with its own last letters      B start_ok the ayah after starts with its first letters
  A no leak  no letters of the next ayah after its end          B no leak  no letters of the previous ayah before it
A candidate that passes all four AND is a real silence is taken (status 'repaired', or 'confirmed' if it is the
current cut). Otherwise the boundary stays for the human (status 'review'), with the best candidate kept.
Writes the new cuts into sd/cuts/<rid>/SSS.json (old cut kept in 'was') and a log sd/repair/<rid>/SSS.json.
"""
import json, os, subprocess, sys
import numpy as np, torch
from transformers import WhisperForConditionalGeneration, WhisperProcessor

sys.path.insert(0, os.path.dirname(__file__))
from sd_edges import norm, find, K

W, RID = sys.argv[1], sys.argv[2]
ONLY = [int(x) for x in sys.argv[3:]]
FF = os.environ.get('FFMPEG','ffmpeg')
SR = 16000
TEXT = open(os.environ['QURAN_TEXT'], encoding='utf8').read().rstrip('\n').split('\n')
SURAS = json.load(open(os.environ['QURAN_LAYOUT'], encoding='utf8'))['S']
WM = 'tarteel-ai/whisper-base-ar-quran'
proc = WhisperProcessor.from_pretrained(WM)
asr = WhisperForConditionalGeneration.from_pretrained(WM, torch_dtype=torch.float16).to('cuda').eval()
DOUBT = {'connected', 'ambiguous', 'shallow', 'extra', 'order', 'align_failed'}


@torch.inference_mode()
def read_many(xs):
    """same greedy reading as one by one, in one batch (every clip is <= 8 s, so one whisper window each)"""
    f = proc(list(xs), sampling_rate=SR, return_tensors='pt').input_features.to('cuda', torch.float16)
    return [norm(t) for t in proc.batch_decode(asr.generate(f, max_new_tokens=160, max_length=None), skip_special_tokens=True)]


def env_of(x):
    n = len(x) // 160
    return 10 * np.log10((x[:n * 160].reshape(n, 160) ** 2).mean(1) + 1e-10)


def silences(env, thr):
    q = env < thr
    d = np.diff(np.concatenate([[0], q.astype(np.int8), [0]]))
    rs = list(zip(np.where(d == 1)[0], np.where(d == -1)[0]))
    out = []
    for a, b in rs:
        if out and a - out[-1][1] < 10:
            out[-1] = (out[-1][0], b)
        else:
            out.append((a, b))
    return [(a, b) for a, b in out if b - a >= 12]


def quietest(env, a, b):
    m = max(6, (b - a) // 4)
    lo, hi = a + m, b - m
    if hi <= lo:
        return (a + b) // 2
    e = np.convolve(env[lo:hi], np.ones(5) / 5, mode='same') if hi - lo >= 5 else env[lo:hi]
    return lo + int(np.argmin(e))


def text_of(s, k):
    first = SURAS[s - 1][0]
    return norm(TEXT[0] if k == 'bas' else TEXT[first + int(k) - 1])


for s in (ONLY or range(1, 115)):
    cj, kj = f'{W}/sd/cuts/{RID}/{s:03}.json', f'{W}/sd/check/{RID}/{s:03}.json'
    if not os.path.exists(cj):
        continue
    doc = json.load(open(cj, encoding='utf8'))
    chk = json.load(open(kj, encoding='utf8')) if os.path.exists(kj) else {'files': {}}
    keys = list(doc['spans'].keys())
    doubt = set()
    for f in doc['flags']:
        if f['kind'] in DOUBT and 'at' in f:
            doubt.add(keys.index(f['at'].split('|')[1]))
    thr_rel = chk.get('thr_over_floor', doc['thr_db'] - doc['floor_db'])
    for i, k in enumerate(keys):
        r = chk['files'].get(k)
        if not r:
            continue
        e = r.get('edges', {})
        if r['edge_in'] > thr_rel or not e.get('start_ok', True) or 'leak_prev' in e:
            if i > 0: doubt.add(i)
        if r['edge_out'] > thr_rel or not e.get('end_ok', True) or 'leak_next' in e:
            if i + 1 < len(keys): doubt.add(i + 1)
    if not doubt:
        continue
    x = np.frombuffer(subprocess.run([FF, '-v', 'error', '-i', f'{W}/sd/src/{RID}/{s:03}.mp3', '-ac', '1', '-ar', str(SR), '-f', 'f32le', '-'], capture_output=True).stdout, np.float32).copy()
    env = env_of(x)
    sil = silences(env, doc['thr_db'])
    log = []
    for j in sorted(doubt):                     # boundary between keys[j-1] and keys[j]
        ka, kb = keys[j - 1], keys[j]
        a0, cut = doc['spans'][ka][0], doc['spans'][ka][1]
        b1 = doc['spans'][kb][1]
        ra, rb = text_of(s, ka), text_of(s, kb)
        nxt_after_b = None
        cands = {round(cut, 2): False}
        for a, b in sil:
            c = quietest(env, a, b) / 100
            if abs(c - cut) <= 3.5 and a0 + 0.5 < c < b1 - 0.5:
                cands[round(c, 2)] = True
        results = []
        cl = sorted(cands.items())
        clips = []
        for c, _ in cl:
            clips += [x[int(max(a0, c - 8) * SR): int(c * SR)], x[int(c * SR): int(min(b1, c + 8) * SR)]]
        heard = read_many(clips)
        for ci, (c, real) in enumerate(cl):
            ha, hb = heard[2 * ci], heard[2 * ci + 1]
            # A's reading must END with A's last letters (A may start mid-ayah: only its end is judged)
            dA, _, eA = find(ra[-K:], ha[-(K + 30):])
            trailA = ha[max(0, len(ha) - (K + 30)) + eA:]
            dn = find(trailA[:K], rb[:K + 6])[0] if len(trailA) >= 3 else 99
            de = find(trailA[:K], ra[-(K + 6):])[0] if len(trailA) >= 3 else 99
            leakA = len(trailA) >= 3 and dn <= max(1, len(trailA[:K]) // 4) and dn < de
            dB, sB, _ = find(rb[:K], hb[:K + 30])
            leadB = hb[:sB]
            leakB = len(leadB) >= 3 and find(leadB[-K:], ra[-(K + 6):])[0] <= max(1, len(leadB[-K:]) // 4)
            ok = (dA <= 2) + (dB <= 2) + (not leakA) + (not leakB)
            lvl = float(env[int(c * 100)] - doc['floor_db']) if int(c * 100) < len(env) else 99
            results.append({'cut': c, 'real_silence': real, 'ok': ok, 'level': round(lvl, 1), 'endA': ha[-20:], 'startB': hb[:20],
                            'leakA': bool(leakA), 'leakB': bool(leakB)})
        best = sorted(results, key=lambda r: (-r['ok'], -r['real_silence'], r['level'], abs(r['cut'] - cut)))[0]
        orig = next((b.get('cut') for b in doc['bounds'] if b['at'] == f'{ka}|{kb}'), cut)
        if best['ok'] == 4 and best['real_silence']:
            status = 'confirmed' if abs(best['cut'] - orig) < 0.02 else 'repaired'
        else:
            status = 'review'
        if status == 'repaired':
            doc['spans'][ka][1] = best['cut']
            doc['spans'][kb][0] = best['cut']
        log.append({'at': f'{ka}|{kb}', 'was': cut, 'now': doc['spans'][ka][1], 'status': status, 'best': best, 'candidates': results})
        print(RID, s, f'{ka}|{kb}', status, cut, '->', doc['spans'][ka][1], 'ok', best['ok'], flush=True)
    doc.setdefault('repairs', [])
    doc['repairs'] = [r for r in doc['repairs'] if r['at'] not in {l['at'] for l in log}] + [{k: v for k, v in l.items() if k != 'candidates'} for l in log]
    json.dump(doc, open(cj, 'w', encoding='utf8'), ensure_ascii=False, indent=0)
    os.makedirs(f'{W}/sd/repair/{RID}', exist_ok=True)
    json.dump(log, open(f'{W}/sd/repair/{RID}/{s:03}.json', 'w', encoding='utf8'), ensure_ascii=False, indent=0)
