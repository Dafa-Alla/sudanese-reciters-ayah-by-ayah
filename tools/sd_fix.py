"""Exact fixes of single boundaries, after a human heard them (sd/fixes.json keeps every one, so a new run of
the cutter can be fixed again the same way).

  venv/Scripts/python.exe tools/sd_fix.py <workDir> read <rid> <sura> <t0> <t1>      what the second model hears there
  venv/Scripts/python.exe tools/sd_fix.py <workDir> apply [rid ...]                   every fix in sd/fixes.json

Kinds of fix (sd/fixes.json, a list):
  {"rid", "s", "at": "A|B", "a": "last words of A", "b": "first words of B", "lo": -6, "hi": 6}
      the letters of a (then b) are forced-aligned (MMS) to the original audio in [cut+lo, cut+hi]; the new cut is the
      quietest 10 ms between a's last letter and b's first one. A repeat outside the window cannot fool it.
  {"rid", "s", "tail": true}
      the last ayah goes on to the end of the voice: what sd_align dropped after it was the reciter's own words
  {"rid", "s", "head": "bas|1", "bas": [t0, t1]}
      the basmala is [t0, t1] (seconds in the original audio); ayah 1 starts where the basmala ends
Each applied fix is checked by the second model: A must end with its own last letters, B start with its first.
"""
import json, os, subprocess, sys
import numpy as np, torch, torchaudio
from transformers import WhisperForConditionalGeneration, WhisperProcessor

sys.path.insert(0, os.path.dirname(__file__))
import sd_text
from sd_edges import norm, find, K

W, CMD = sys.argv[1], sys.argv[2]
FF = os.environ.get('FFMPEG','ffmpeg')
SR = 16000
TEXT = sd_text.load()
SURAS = json.load(open(os.environ['QURAN_LAYOUT'], encoding='utf8'))['S']
WM = 'tarteel-ai/whisper-base-ar-quran'
proc = WhisperProcessor.from_pretrained(WM)
asr = WhisperForConditionalGeneration.from_pretrained(WM, torch_dtype=torch.float16).to('cuda').eval()
_mms = {}


def audio(rid, s):
    r = subprocess.run([FF, '-v', 'error', '-i', f'{W}/sd/src/{rid}/{s:03}.mp3', '-ac', '1', '-ar', str(SR), '-f', 'f32le', '-'], capture_output=True)
    return np.frombuffer(r.stdout, np.float32).copy()


@torch.inference_mode()
def hear(clips):
    """second model; a clip over 28 s is read in 25 s pieces"""
    out = []
    for c in clips:
        parts = [c[i:i + 25 * SR] for i in range(0, max(1, len(c)), 25 * SR)] or [c]
        f = proc(parts, sampling_rate=SR, return_tensors='pt').input_features.to('cuda', torch.float16)
        out.append(' '.join(proc.batch_decode(asr.generate(f, max_new_tokens=220, max_length=None), skip_special_tokens=True)))
    return out


def env_of(x):
    n = len(x) // 160
    e = 10 * np.log10((x[:n * 160].reshape(n, 160) ** 2).mean(1) + 1e-10)
    return np.convolve(e, np.ones(3) / 3, mode='same')


def ayah(s, k):
    return TEXT[0] if k == 'bas' else TEXT[SURAS[s - 1][0] + int(k) - 1]


@torch.inference_mode()
def align(x, words_a, words_b, key_b):
    """(t1, t2, score) in seconds within x: end of words_a's last letter, start of words_b's first letter"""
    if 'm' not in _mms:
        b = torchaudio.pipelines.MMS_FA
        _mms['m'] = b.get_model(with_star=False).to('cuda').eval()
        _mms['i'] = {c: i for i, c in enumerate(b.get_labels(star=None))}
    ta = sd_text.skeleton(words_a, None)
    tb = sd_text.skeleton(words_b, key_b)
    toks = ta + tb
    e, _ = _mms['m'](torch.from_numpy(x)[None].to('cuda'))
    e = torch.log_softmax(e, -1)[0].float().cpu()
    tg = torch.tensor([[_mms['i'][c] for c in toks]], dtype=torch.int32)
    ali, sc = torchaudio.functional.forced_align(e[None], tg, blank=0)
    sp = torchaudio.functional.merge_tokens(ali[0], sc[0].exp())
    fps = e.shape[0] / (len(x) / SR)
    return sp[len(ta) - 1].end / fps, sp[len(ta)].start / fps, float(np.mean([t.score for t in sp]))


def check(x, s, ka, kb, spans):
    """the second model's reading of the end of A and the start of B, judged as sd_edges does"""
    a0, c = spans[ka]
    b1 = spans[kb][1] if kb else None
    clips = [x[int(max(a0, c - 8) * SR):int(c * SR)]]
    if kb:
        clips.append(x[int(c * SR):int(min(b1, c + 8) * SR)])
    h = [norm(t) for t in hear(clips)]
    ra = norm(ayah(s, ka))
    ok = {'A_end': find(ra[-K:], h[0][-(K + 30):])[0] <= 2}
    if kb:
        ok['B_start'] = find(norm(ayah(s, kb))[:K], h[1][:K + 30])[0] <= 2
    return ok, h


def save(rid, s, d):
    json.dump(d, open(f'{W}/sd/cuts/{rid}/{s:03}.json', 'w', encoding='utf8'), ensure_ascii=False, indent=0)


if CMD == 'read':
    rid, s, t0, t1 = sys.argv[3], int(sys.argv[4]), float(sys.argv[5]), float(sys.argv[6])
    x = audio(rid, s)
    print(hear([x[int(t0 * SR):int(t1 * SR)]])[0])
    sys.exit()

def words(t, n, last):
    w = t.split()
    return ' '.join(w[-n:] if last else w[:n])


if CMD == 'auto':
    # Every boundary the checks still doubt (sd/check edges: an end or a start not read as the text, or a
    # neighbour's letters) gets the same exact alignment from a few windows; a new cut is kept only when the second
    # model then reads A ending with its own last letters AND B starting with its first ones.
    rid = sys.argv[3]
    ss = [int(v) for v in sys.argv[4:]] or range(1, 115)
    changed = []
    for s in ss:
        cj, kj = f'{W}/sd/cuts/{rid}/{s:03}.json', f'{W}/sd/check/{rid}/{s:03}.json'
        if not os.path.exists(kj):
            continue
        d, chk = json.load(open(cj, encoding='utf8')), json.load(open(kj, encoding='utf8'))
        sp = d['spans']
        keys = list(sp)
        manual = {f['at'] for f in d.get('fixes', []) if 'auto' not in f}
        todo = set()
        for i, k in enumerate(keys):
            e = (chk['files'].get(k) or {}).get('edges', {})
            if i > 0 and (not e.get('start_ok', True) or 'leak_prev' in e):
                todo.add(i)
            if i + 1 < len(keys) and (not e.get('end_ok', True) or 'leak_next' in e):
                todo.add(i + 1)
        todo = [j for j in sorted(todo) if f'{keys[j - 1]}|{keys[j]}' not in manual and keys[j] != 'bas']
        if not todo:
            continue
        x = audio(rid, s)
        for j in todo:
            ka, kb = keys[j - 1], keys[j]
            c = sp[ka][1]
            ok0, _ = check(x, s, ka, kb, sp)
            if all(ok0.values()):
                continue
            ta, tb = ayah(s, ka), ayah(s, kb)
            key_b = (s, int(kb))
            best = None
            for lo, hi, na, nb in ((-6, 6, 3, 3), (-0.4, 8, 3, 3), (-8, 0.4, 3, 3), (-3, 3, 2, 2), (-10, 10, 4, 4)):
                a0, b1 = max(sp[ka][0] + 0.3, c + lo), min(sp[kb][1] - 0.3, c + hi)
                if b1 - a0 < 1.0:
                    continue
                try:
                    t1, t2, score = align(x[int(a0 * SR):int(b1 * SR)], words(ta, na, True), words(tb, nb, False), key_b)
                except Exception:
                    continue
                t1, t2 = a0 + t1, a0 + t2
                env = env_of(x[int(t1 * SR):int(t2 * SR) + 160])
                new = round(t1 + (int(np.argmin(env)) / 100 if len(env) else (t2 - t1) / 2), 3)
                if not (sp[ka][0] + 0.3 < new < sp[kb][1] - 0.3) or abs(new - c) < 0.02:
                    continue
                trial = {**sp, ka: [sp[ka][0], new], kb: [new, sp[kb][1]]}
                ok, h = check(x, s, ka, kb, trial)
                if all(ok.values()):
                    best = (new, score, h)
                    break
            if best:
                new, score, h = best
                sp[ka][1] = sp[kb][0] = new
                d.setdefault('fixes', [])
                d['fixes'] = [f for f in d['fixes'] if f['at'] != f'{ka}|{kb}'] + [{'at': f'{ka}|{kb}', 'was': c, 'now': new, 'score': round(score, 2), 'auto': True}]
                changed.append(s)
                print(rid, s, f'{ka}|{kb}', c, '->', new, '|', h[0][-30:], '/', h[1][:30], flush=True)
            else:
                print(rid, s, f'{ka}|{kb}', 'kept', c, ok0, flush=True)
        d['spans'] = sp
        save(rid, s, d)
    print('RECUT', rid, ' '.join(map(str, sorted(set(changed)))))
    sys.exit()

def level(x, t, floor):
    """loudness at a cut over the floor, dB: the quietest 30 ms within 20 ms of it"""
    i = int(t * SR)
    e = env_of(x[max(0, i - 400):i + 400])
    return float(e.min() - floor) if len(e) else 99.0


SIDE_OF = (('end not read', 'end'), ('start not read', 'start'), ("next ayah's", 'end'), ("previous ayah's", 'start'), ('extra at end', 'end'),
           ('extra at start', 'start'), ('sound at file end', 'end'), ('sound at file start', 'start'))


def review_items(rid):
    """every place still listed for review (sd/review/<rid>.csv, not the connected-only ones, and the seams to hear)
    -> {sura: {boundary index j (between keys[j-1] and keys[j]) or 'tail'/'head': [reasons]}}"""
    import csv
    out = {}
    for x in csv.DictReader(open(f'{W}/sd/review/{rid}.csv', encoding='utf-8-sig')):
        parts = [p.strip() for p in x['reasons'].split(';') if p.strip()]
        if all(p.startswith('connected') for p in parts):
            continue
        s, k = int(x['sura']), x['ayah']
        keys = list(json.load(open(f'{W}/sd/cuts/{rid}/{s:03}.json', encoding='utf8'))['spans'])
        k = 'bas' if k in ('0', 'bas') else str(int(k))
        i = keys.index(k)
        for p in parts:
            if p.startswith('connected'):
                continue
            sides = [v for t, v in SIDE_OF if p.startswith(t)]
            if not sides:
                sides = ['start', 'end']             # weak match, low letter fit, shallow: both of its ends
            if p.startswith('shallow'):
                sides = ['end'] if p.endswith('at end') else ['start'] if p.endswith('at start') else sides
            for side in sides:
                j = i if side == 'start' else i + 1
                j = 'head' if j == 0 else 'tail' if j == len(keys) else j
                out.setdefault(s, {}).setdefault(j, []).append(p)
    for line in open(f'{W}/sd/review/{rid}_seams.md', encoding='utf8'):
        if '| listen |' in line:
            c = [t.strip() for t in line.strip().strip('|').split('|')]
            s = int(c[0])
            keys = list(json.load(open(f'{W}/sd/cuts/{rid}/{s:03}.json', encoding='utf8'))['spans'])
            out.setdefault(s, {}).setdefault(keys.index(c[2]), []).append('seam: ' + c[-1])
    return out


if CMD == 'review':
    # Each listed place gets a verdict. Candidates: the current cut and the exact-letter cuts from a few windows;
    # each is read by the second model (A's end, B's start). Of those read right, the quietest is taken (a new
    # one only if it is 3 dB quieter or the current one is read wrong).
    rid = sys.argv[3]
    items = review_items(rid)
    rows, changed = [], set()
    for s in sorted(items):
        cj = f'{W}/sd/cuts/{rid}/{s:03}.json'
        d = json.load(open(cj, encoding='utf8'))
        sp, keys = d['spans'], list(d['spans'])
        x = audio(rid, s)
        for j, why in sorted(items[s].items(), key=lambda v: str(v[0])):
            if j in ('head', 'tail'):
                k = keys[0] if j == 'head' else keys[-1]
                a0, b1 = sp[k]
                h = [norm(t) for t in hear([x[int(a0 * SR):int(min(b1, a0 + 8) * SR)], x[int(max(a0, b1 - 8) * SR):int(b1 * SR)]])]
                ref = norm(ayah(s, k))
                st = find(ref[:K], h[0][:K + 30])[0] <= 2
                en = find(ref[-K:], h[1][-(K + 30):])[0] <= 2
                ok = st if j == 'head' else en
                rows.append({'s': s, 'at': f'{j}:{k}', 'why': why, 'verdict': 'ok' if ok else 'listen', 'was': None, 'now': None,
                             'A': h[1][-30:] if j == 'tail' else '', 'B': h[0][:30] if j == 'head' else ''})
                continue
            ka, kb = keys[j - 1], keys[j]
            c = sp[ka][1]
            cands = {round(c, 3)}
            ta, tb = ayah(s, ka), ayah(s, kb)
            key_b = (s, int(kb)) if kb != 'bas' else None
            for lo, hi, na, nb in ((-6, 6, 3, 3), (-0.4, 8, 3, 3), (-8, 0.4, 3, 3), (-3, 3, 2, 2), (-10, 10, 4, 4)):
                a0, b1 = max(sp[ka][0] + 0.3, c + lo), min(sp[kb][1] - 0.3, c + hi)
                if b1 - a0 < 1.0:
                    continue
                try:
                    t1, t2, _ = align(x[int(a0 * SR):int(b1 * SR)], words(ta, na, True), words(tb, nb, False), key_b)
                except Exception:
                    continue
                t1, t2 = a0 + t1, a0 + t2
                env = env_of(x[int(t1 * SR):int(t2 * SR) + 160])
                new = round(t1 + (int(np.argmin(env)) / 100 if len(env) else (t2 - t1) / 2), 3)
                if sp[ka][0] + 0.3 < new < sp[kb][1] - 0.3:
                    cands.add(new)
            res = []
            for t in sorted(cands):
                trial = {**sp, ka: [sp[ka][0], t], kb: [t, sp[kb][1]]}
                ok, h = check(x, s, ka, kb, trial)
                res.append({'t': t, 'ok': all(ok.values()), 'lvl': level(x, t, d['floor_db']), 'A': h[0][-30:], 'B': h[1][:30]})
            cur = next(r for r in res if abs(r['t'] - round(c, 3)) < 1e-6)
            good = sorted([r for r in res if r['ok']], key=lambda r: r['lvl'])
            if not good:
                verdict, pick = 'listen', cur
            elif cur['ok'] and (good[0] is cur or cur['lvl'] - good[0]['lvl'] < 3):
                verdict, pick = 'ok', cur
            else:
                verdict, pick = 'moved', good[0]
            if verdict == 'moved':
                sp[ka][1] = sp[kb][0] = pick['t']
                d.setdefault('fixes', [])
                d['fixes'] = [f for f in d['fixes'] if f['at'] != f'{ka}|{kb}'] + [{'at': f'{ka}|{kb}', 'was': c, 'now': pick['t'], 'review': True}]
                changed.add(s)
            rows.append({'s': s, 'at': f'{ka}|{kb}', 'why': why, 'verdict': verdict, 'was': c, 'now': pick['t'],
                         'lvl_was': round(cur['lvl'], 1), 'lvl_now': round(pick['lvl'], 1), 'A': pick['A'], 'B': pick['B']})
            print(rid, s, f'{ka}|{kb}', verdict, c, '->', pick['t'], f"{cur['lvl']:.1f}->{pick['lvl']:.1f} dB", '|', pick['A'][-25:], '/', pick['B'][:25], flush=True)
        if s in changed:
            d['spans'] = sp
            save(rid, s, d)
    json.dump(rows, open(f'{W}/sd/review/{rid}_resolved.json', 'w', encoding='utf8'), ensure_ascii=False, indent=0)
    from collections import Counter
    print(rid, 'review', len(rows), dict(Counter(r['verdict'] for r in rows)))
    print('RECUT', rid, ' '.join(map(str, sorted(changed))))
    sys.exit()

fixes = json.load(open(f'{W}/sd/fixes.json', encoding='utf8'))
only = sys.argv[3:]
done = {}
for fx in fixes:
    rid, s = fx['rid'], fx['s']
    if only and rid not in only:
        continue
    cj = f'{W}/sd/cuts/{rid}/{s:03}.json'
    d = json.load(open(cj, encoding='utf8'))
    x = audio(rid, s)
    sp = d['spans']
    keys = list(sp)
    if 'at' in fx:
        ka, kb = fx['at'].split('|')
        c = sp[ka][1]
        lo, hi = max(sp[ka][0], c + fx.get('lo', -6)), min(sp[kb][1], c + fx.get('hi', 6))
        t1, t2, score = align(x[int(lo * SR):int(hi * SR)], fx['a'], fx['b'], (s, int(kb)) if kb != 'bas' else None)
        t1, t2 = lo + t1, lo + t2
        env = env_of(x[int(t1 * SR):int(t2 * SR) + 160])
        new = round(t1 + (int(np.argmin(env)) / 100 if len(env) else (t2 - t1) / 2), 3)
        was = c
        sp[ka][1] = sp[kb][0] = new
        ok, h = check(x, s, ka, kb, sp)
        note = {'at': fx['at'], 'was': was, 'now': new, 'letters': [round(t1, 2), round(t2, 2)], 'score': round(score, 2), 'ok': ok}
    elif fx.get('tail'):
        ka = keys[-1]
        env = env_of(x)
        thr = d['thr_db']
        live = np.where(env > thr)[0]
        end = min(len(x) / SR, live[-1] / 100 + 0.35) if len(live) else sp[ka][1]
        was = sp[ka][1]
        sp[ka][1] = round(max(was, end), 3)
        ok, h = check(x, s, ka, None, sp)
        note = {'at': f'{ka}|end', 'was': was, 'now': sp[ka][1], 'ok': ok}
    elif 'head' in fx:
        if fx['bas'] == 'auto':
            # sd_align dropped the basmala as said outside the sura: it is from the voice's start to the head cut
            env = env_of(x[:int(d['head']['start'] * SR)])
            live = np.where(env > d['thr_db'])[0]
            t1 = d['head']['start']
            t0 = round(max(0.0, live[0] / 100 - 0.25), 3) if len(live) else 0.0
        else:
            t0, t1 = fx['bas']
        was = [sp['bas'][:], sp['1'][:]]
        sp['bas'] = [t0, t1]
        sp['1'][0] = t1
        ok, h = check(x, s, 'bas', '1', sp)
        note = {'at': 'bas|1', 'was': was, 'now': [sp['bas'], sp['1']], 'ok': ok}
    d['spans'] = sp
    d.setdefault('fixes', [])
    d['fixes'] = [f for f in d['fixes'] if f['at'] != note['at']] + [note]
    save(rid, s, d)
    done.setdefault(rid, set()).add(s)
    print(rid, s, note['at'], note['was'], '->', note['now'], note.get('score', ''), note['ok'], '|', ' / '.join(t[-40:] if i == 0 else t[:40] for i, t in enumerate(h)), flush=True)
for rid, ss in done.items():
    print('RECUT', rid, ' '.join(map(str, sorted(ss))))
