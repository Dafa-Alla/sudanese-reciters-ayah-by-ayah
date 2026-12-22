"""Find every ayah (and the basmala) in a sura recording, and choose each cut in a measured silence.

  venv/Scripts/python.exe tools/sd_align.py <workDir> <rid> [sura ...]

<work>/sd/src/<rid>/SSS.mp3   ->   <work>/sd/cuts/<rid>/SSS.json

How a cut is chosen (accuracy first, nothing estimated):
1. MMS forced-alignment model (torchaudio MMS_FA) on the whole sura, 30 s windows, 20 ms frames.
2. Its greedy reading is aligned with the approved text (edlib, the text wholly inside the reading,
   so anything said before or after - isti'adha, sadaqa - is left out). Runs of >= 4 exact letters are anchors.
3. Around every boundary the text between the two nearest anchors is force-aligned to that audio alone:
   t1 = end of the last letter of the ayah, t2 = start of the first letter of the next.
4. The cut is the quietest point of a measured silence (energy below the sura's own threshold for >= 120 ms)
   found between t1 and t2 (0.2 s slack). No silence there -> 'connected' (cut at the energy minimum, flagged).
   Two real silences with speech between -> 'ambiguous' (flagged). Speech left between the ayat -> 'extra'.
Every flag goes to the review list; nothing is dropped from inside a sura. Only before the first unit and after the
last is audio left out, and that audio is described (duration of speech, what the model heard) for review.
"""
import json, os, subprocess, sys, time
import numpy as np
import torch, torchaudio
import edlib

sys.path.insert(0, os.path.dirname(__file__))
import sd_text

W, RID = sys.argv[1], sys.argv[2]
ONLY = [int(x) for x in sys.argv[3:]]
FF = os.environ.get('FFMPEG','ffmpeg')
SR, HOP = 16000, 320            # model frames: 20 ms
FPS = SR / HOP
ENV_HOP = 160                   # energy frames: 10 ms
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
bundle = torchaudio.pipelines.MMS_FA
model = bundle.get_model(with_star=False).to(dev).eval()
LABELS = bundle.get_labels(star=None)
IDX = {c: i for i, c in enumerate(LABELS)}
BLANK = 0
assert LABELS[0] == '-', LABELS

TEXT = sd_text.load()
SURAS = json.load(open(os.environ['QURAN_LAYOUT'], encoding='utf8'))['S']
OUTSIDE = {"isti'adha": "a'wthballhmnalshytanalrjym", 'basmala': 'bsmallhalrhmanalrhym', 'sadaqa': "sdqallhal'zym", 'takbir': 'allhakbr', 'amin': 'amyn'}


def decode(path):
    r = subprocess.run([FF, '-v', 'error', '-i', path, '-ac', '1', '-ar', str(SR), '-f', 'f32le', '-'], capture_output=True)
    if r.returncode or r.stderr.strip():
        print('  decode:', r.stderr.decode()[:300])
    return np.frombuffer(r.stdout, np.float32).copy()


@torch.inference_mode()
def emissions(x):
    N, C, ctx = len(x), 30 * SR, 2 * SR
    out = []
    for s in range(0, N, C):
        a, b = max(0, s - ctx), min(N, s + C + ctx)
        seg = torch.from_numpy(x[a:b])[None].to(dev)
        e, _ = model(seg)
        e = torch.log_softmax(e, -1)[0].float().cpu()
        f0 = (s - a) // HOP
        n = (min(C, N - s)) // HOP
        out.append(e[f0:f0 + n])
    return torch.cat(out)


def greedy(em):
    ids = em.argmax(-1).numpy()
    chars, times = [], []
    prev = -1
    for t, i in enumerate(ids):
        if i != prev and i != BLANK:
            chars.append(LABELS[i]); times.append(t)
        prev = i
    return ''.join(chars), np.array(times)


def envelope(x):
    n = len(x) // ENV_HOP
    fr = x[:n * ENV_HOP].reshape(n, ENV_HOP)
    p = (fr ** 2).mean(1)
    p3 = np.convolve(p, np.ones(3) / 3, mode='same')    # 30 ms window
    return 10 * np.log10(p3 + 1e-10)


def runs(mask):
    """[(start, end)) of True runs."""
    d = np.diff(np.concatenate([[0], mask.astype(np.int8), [0]]))
    return list(zip(np.where(d == 1)[0], np.where(d == -1)[0]))


def walk(cigar, tstart, qlen):
    """query index -> (target index or -1, op)."""
    qi, ti = 0, tstart
    m = [(-1, 'I')] * qlen
    num = ''
    for ch in cigar:
        if ch.isdigit():
            num += ch; continue
        k = int(num); num = ''
        for _ in range(k):
            if ch in '=X':
                m[qi] = (ti, ch); qi += 1; ti += 1
            elif ch == 'I':
                m[qi] = (-1, 'I'); qi += 1
            elif ch == 'D':
                ti += 1
    assert qi == qlen
    return m


def local_align(em, f_from, f_to, tokens):
    """Forced alignment of tokens to frames [f_from, f_to). Returns per-token (start, end) frames (absolute) and mean score."""
    seg = em[f_from:f_to]
    tg = torch.tensor([[IDX[c] for c in tokens]], dtype=torch.int32)
    if seg.shape[0] < len(tokens) + sum(1 for i in range(1, len(tokens)) if tokens[i] == tokens[i - 1]):
        return None
    ali, sc = torchaudio.functional.forced_align(seg[None], tg, blank=BLANK)
    spans = torchaudio.functional.merge_tokens(ali[0], sc[0].exp())
    if len(spans) != len(tokens):
        return None
    return [(f_from + s.start, f_from + s.end) for s in spans], float(np.mean([s.score for s in spans]))


def similar(a, b):
    if not a:
        return 1.0
    return edlib.align(b, a, mode='HW')['editDistance'] / max(1, len(b))


def process(s):
    src = f'{W}/sd/src/{RID}/{s:03}.mp3'
    out = f'{W}/sd/cuts/{RID}/{s:03}.json'
    first, count = SURAS[s - 1][:2]
    units = []          # (key, tokens)
    if s not in (1, 9):
        units.append(('bas', sd_text.skeleton(TEXT[0], (1, 1))))
    for n in range(1, count + 1):
        units.append((n, sd_text.skeleton(TEXT[first + n - 1], (s, n))))
    t0 = time.time()
    x = decode(src)
    dur = len(x) / SR
    em = emissions(x)
    T = em.shape[0]
    hyp, htime = greedy(em)
    env = envelope(x)
    live = env[env > -90]
    floor, speech = np.percentile(live, 5), np.percentile(live, 75)
    thr = floor + 0.33 * (speech - floor)
    quiet = env < thr
    raw = runs(quiet)
    merged = []
    for a, b in raw:                     # a blip under 100 ms between two quiet runs is not speech
        if merged and a - merged[-1][1] < 10:
            merged[-1] = (merged[-1][0], b)
        else:
            merged.append((a, b))
    sil = [(a, b) for a, b in merged if b - a >= 12]            # >= 120 ms
    deep = floor + 0.15 * (speech - floor)

    def build_ref(us):
        ref, rng = '', []
        for k, tk in us:
            rng.append((len(ref), len(ref) + len(tk))); ref += tk
        return ref, rng

    ref, rng = build_ref(units)
    res = edlib.align(ref, hyp, mode='HW', task='path')
    loc = res['locations'][0]
    m = walk(res['cigar'], loc[0], len(ref))
    ops = ''.join(o for _, o in m)
    # anchors: exact letters inside runs of >= 4 exact letters
    eq = np.array([o == '=' for o in ops])
    anchor = np.zeros(len(ref), bool)
    for a, b in runs(eq):
        if b - a >= 4:
            anchor[a:b] = True
    match = [float(eq[a:b].mean()) if b > a else 0 for a, b in rng]
    flags = []
    if units[0][0] == 'bas' and match[0] < 0.35:
        # no basmala recited: drop it and align again
        flags.append({'unit': 'bas', 'kind': 'no_basmala', 'match': round(match[0], 2)})
        units = units[1:]
        ref, rng = build_ref(units)
        res = edlib.align(ref, hyp, mode='HW', task='path')
        loc = res['locations'][0]
        m = walk(res['cigar'], loc[0], len(ref))
        ops = ''.join(o for _, o in m)
        eq = np.array([o == '=' for o in ops])
        anchor = np.zeros(len(ref), bool)
        for a, b in runs(eq):
            if b - a >= 4:
                anchor[a:b] = True
        match = [float(eq[a:b].mean()) if b > a else 0 for a, b in rng]
    aidx = np.where(anchor)[0]
    h0, hE = loc[0], loc[1]
    aframe = {int(i): int(htime[m[i][0]]) for i in aidx}

    def anchor_before(i, back=0):
        c = aidx[aidx <= i]
        return int(c[-1 - back]) if len(c) > back else None

    def anchor_after(i, fwd=0):
        c = aidx[aidx >= i]
        return int(c[fwd]) if len(c) > fwd else None

    def letters_between(e, f):
        """(t1, t2) seconds: end of ref[e] and start of ref[f], from a local forced alignment between anchors."""
        for widen in range(4):
            a = anchor_before(e, widen) if e is not None else None
            c = anchor_after(f, widen) if f is not None else None
            if e is None:          # the head: from where the text begins in the reading, not from the file start
                a = None
                fa = max(int(htime[h0 - 1]) + 2 if h0 > 0 else 0, int(htime[h0]) - 25)
            else:
                fa = aframe[a] if a is not None else max(0, aframe[c] - int(8 * FPS))
            if f is None:          # the tail: up to where the text ends in the reading
                c = None
                fc = min(int(htime[hE + 1]) - 1 if hE + 1 < len(htime) else T, int(htime[hE]) + 40)
            else:
                fc = aframe[c] + 1 if c is not None else min(T, aframe[a] + int(8 * FPS))
            ta = a if a is not None else 0
            tc = c if c is not None else len(ref) - 1
            r = local_align(em, fa, fc, ref[ta:tc + 1])
            if r:
                spans, score = r
                t1 = spans[e - ta][1] / FPS if e is not None else None
                t2 = spans[f - ta][0] / FPS if f is not None else None
                return t1, t2, score
        return None, None, None

    def silences_in(lo, hi):
        L, H = int(lo * 100), int(hi * 100)
        return [(a, b) for a, b in sil if b > L and a < H]

    def quietest(a, b):
        """The quietest 10 ms in the middle half of a silence: never at its edges, where a soft letter may begin or end."""
        m = max(6, (b - a) // 4)
        lo, hi = a + m, b - m
        if hi <= lo:
            return (a + b) // 2
        e = np.convolve(env[lo:hi], np.ones(5) / 5, mode='same') if hi - lo >= 5 else env[lo:hi]
        return lo + int(np.argmin(e))

    def voiced(a_s, b_s):
        a, b = int(max(0, a_s) * 100), int(min(dur, b_s) * 100)
        return float((~quiet[a:b]).sum()) / 100 if b > a else 0.0

    cuts = []           # cut time between unit i and i+1 (seconds)
    info = []
    for i in range(len(units) - 1):
        e, f = rng[i][1] - 1, rng[i + 1][0]
        t1, t2, score = letters_between(e, f)
        key = f'{units[i][0]}|{units[i + 1][0]}'
        if t1 is None:
            flags.append({'at': key, 'kind': 'align_failed'})
            prev = cuts[-1] if cuts else 0
            cuts.append(prev); info.append({'at': key}); continue
        lo, hi = min(t1, t2) - 0.2, max(t1, t2) + 0.2
        cand = silences_in(lo, hi)
        real = [(a, b) for a, b in cand if b - a >= 25]
        item = {'at': key, 't1': round(t1, 3), 't2': round(t2, 3), 'score': round(score, 3)}
        if not cand:
            a, b = int(min(t1, t2) * 100), int(max(t1, t2) * 100) + 1
            k = quietest(max(0, a - 5), min(len(env), b + 5))
            item.update(kind='connected', cut=k / 100, level=round(float(env[k] - floor), 1))
            flags.append({'at': key, 'kind': 'connected', 'cut': k / 100, 'level_db_over_floor': round(float(env[k] - floor), 1)})
        else:
            best = max(cand, key=lambda r: r[1] - r[0])
            k = quietest(*best)
            item.update(kind='silence', cut=k / 100, sil=[best[0] / 100, best[1] / 100], level=round(float(env[k] - floor), 1))
            if len(real) > 1:
                flags.append({'at': key, 'kind': 'ambiguous', 'silences': [[a / 100, b / 100] for a, b in real], 'cut': k / 100})
            if env[k] - floor > 0.25 * (speech - floor):
                flags.append({'at': key, 'kind': 'shallow', 'cut': k / 100, 'level_db_over_floor': round(float(env[k] - floor), 1)})
        if t2 - t1 > 1.0 and voiced(t1 + 0.35, t2 - 0.35) > 0.6:
            flags.append({'at': key, 'kind': 'extra', 't1': round(t1, 2), 't2': round(t2, 2), 'voiced': voiced(t1 + 0.35, t2 - 0.35)})
        if cuts and item['cut'] <= cuts[-1] + 0.05:
            flags.append({'at': key, 'kind': 'order', 'cut': item['cut'], 'prev': cuts[-1]})
        cuts.append(item['cut']); info.append(item)

    # head: the silence just before the first letter
    _, t2, _ = letters_between(None, 0)
    head = {'t2': t2}
    start = 0.0
    if t2 is not None:
        before = [(a, b) for a, b in sil if a / 100 < t2 + 0.2 and b / 100 <= t2 + 0.25]
        if before:
            a, b = before[-1]
            k = quietest(a, b)
            start = max(k / 100, b / 100 - 0.3)
        head.update(start=start, dropped_voiced=voiced(0, start))
        if voiced(0, start) > 0.4:
            s0, s1 = int(start * FPS), 0
            heard = hyp[: np.searchsorted(htime, int(start * FPS))]
            head['heard'] = heard
            head['like'] = {k: round(similar(heard, v), 2) for k, v in OUTSIDE.items()}
            if not any(v < 0.45 for v in head['like'].values()):
                flags.append({'unit': 'head', 'kind': 'dropped_speech', 'seconds': voiced(0, start), 'heard': heard})
    else:
        flags.append({'unit': 'head', 'kind': 'align_failed'})
    # tail: the silence just after the last letter
    t1, _, _ = letters_between(len(ref) - 1, None)
    tail = {'t1': t1}
    end = dur
    if t1 is not None:
        after = [(a, b) for a, b in sil if b / 100 > t1 - 0.2 and a / 100 >= t1 - 0.25]
        if after:
            a, b = after[0]
            k = quietest(a, b)
            end = min(k / 100, a / 100 + 0.3) if b < len(env) - 1 else min(dur, a / 100 + 0.3)
            end = max(end, a / 100 + 0.05)
        tail.update(end=end, dropped_voiced=voiced(end, dur))
        if voiced(end, dur) > 0.4:
            heard = hyp[np.searchsorted(htime, int(end * FPS)):]
            tail['heard'] = heard
            tail['like'] = {k: round(similar(heard, v), 2) for k, v in OUTSIDE.items()}
            if not any(v < 0.45 for v in tail['like'].values()):
                flags.append({'unit': 'tail', 'kind': 'dropped_speech', 'seconds': voiced(end, dur), 'heard': heard})
    else:
        flags.append({'unit': 'tail', 'kind': 'align_failed'})

    bounds = [start] + cuts + [end]
    spans = {str(units[i][0]): [round(bounds[i], 3), round(bounds[i + 1], 3)] for i in range(len(units))}
    for i, (k, _) in enumerate(units):
        if match[i] < 0.35:
            flags.append({'unit': k, 'kind': 'weak_match', 'match': round(match[i], 2)})
        if bounds[i + 1] - bounds[i] < 0.6:
            flags.append({'unit': k, 'kind': 'too_short', 'seconds': round(bounds[i + 1] - bounds[i], 2)})
    doc = {'sura': s, 'rid': RID, 'seconds': round(dur, 3), 'floor_db': round(float(floor), 1), 'speech_db': round(float(speech), 1),
           'thr_db': round(float(thr), 1), 'edit': res['editDistance'], 'ref_len': len(ref), 'hyp_len': len(hyp),
           'match': {str(units[i][0]): round(match[i], 3) for i in range(len(units))},
           'spans': spans, 'bounds': info, 'head': head, 'tail': tail, 'flags': flags, 'took': round(time.time() - t0, 1)}
    os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump(doc, open(out, 'w', encoding='utf8'), ensure_ascii=False, indent=0)
    kinds = {}
    for f in flags:
        kinds[f['kind']] = kinds.get(f['kind'], 0) + 1
    print(f'{RID} {s:03} {dur/60:.1f}min units={len(units)} edit={res["editDistance"]/len(ref):.2f} flags={kinds} {doc["took"]}s', flush=True)


for s in (ONLY or range(1, 115)):
    if not os.path.exists(f'{W}/sd/src/{RID}/{s:03}.mp3'):
        print(RID, s, 'no source yet'); continue
    process(s)
