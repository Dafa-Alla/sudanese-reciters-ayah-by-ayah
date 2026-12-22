"""Independent checks of every cut ayah file, not trusting the aligner that chose the cuts.

  venv/Scripts/python.exe tools/sd_check.py <workDir> <rid> [sura ...]   ->  <work>/sd/check/<rid>/SSS.json

Per file (SSS000 basmala and SSSAAA ayat), from the MP3 as the app will play it:
 edges  - energy of the first and last 40 ms against the sura's own silence threshold: a letter cut in
          the middle leaves sound at the edge;
 asr    - a second, different model trained on Quran recitation (tarteel-ai/whisper-base-ar-quran) reads the
          file alone; its first and last words are compared with the approved text, and with the neighbour
          ayat's edge words (a leaked word from the next or previous ayah);
 fit    - MMS forced alignment of the file to its own text: mean letter confidence (very low = wrong audio).
The ASR model knows the Quran and may complete a cut word from memory, so 'edges' is the guard for a clipped
letter; 'asr' is the guard for a wrong or leaked word.
"""
import json, os, re, subprocess, sys
import numpy as np
import torch, torchaudio
import edlib
from transformers import WhisperForConditionalGeneration, WhisperProcessor

sys.path.insert(0, os.path.dirname(__file__))
import sd_text

W, RID = sys.argv[1], sys.argv[2]
ONLY = [int(x) for x in sys.argv[3:]]
FF = os.environ.get('FFMPEG','ffmpeg')
SR = 16000
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
TEXT = sd_text.load()
SURAS = json.load(open(os.environ['QURAN_LAYOUT'], encoding='utf8'))['S']

bundle = torchaudio.pipelines.MMS_FA
mms = bundle.get_model(with_star=False).to(dev).eval()
LABELS = bundle.get_labels(star=None)
IDX = {c: i for i, c in enumerate(LABELS)}
WM = 'tarteel-ai/whisper-base-ar-quran'
proc = WhisperProcessor.from_pretrained(WM)
ASR_DT = torch.float16 if dev == 'cuda' else torch.float32
asr = WhisperForConditionalGeneration.from_pretrained(WM, torch_dtype=ASR_DT).to(dev).eval()

DIAC = re.compile('[\u064b-\u065f\u0670\u06d6-\u06ed\u0640]')


def norm(t):
    t = DIAC.sub('', t)
    t = t.replace('ٱ', 'ا').replace('أ', 'ا').replace('إ', 'ا').replace('آ', 'ا').replace('ى', 'ي').replace('ة', 'ه')
    t = t.replace('ؤ', 'و').replace('ئ', 'ي').replace('ء', '')
    t = re.sub('[^\u0621-\u064a ]', '', t)
    return ' '.join(t.split())


def wdist(a, b):
    if not a or not b:
        return 1.0
    return edlib.align(a, b)['editDistance'] / max(len(a), len(b))


def decode(path):
    r = subprocess.run([FF, '-v', 'error', '-i', path, '-ac', '1', '-ar', str(SR), '-f', 'f32le', '-'], capture_output=True)
    return np.frombuffer(r.stdout, np.float32).copy(), r.stderr.decode().strip()


@torch.inference_mode()
def transcribe(x):
    outs = []
    for s in range(0, len(x), 28 * SR):     # whisper reads 30 s; long ayat in pieces
        seg = x[max(0, s - SR // 2): s + 28 * SR + SR // 2] if s else x[: 28 * SR + SR // 2]
        f = proc(seg, sampling_rate=SR, return_tensors='pt').input_features.to(dev, ASR_DT)
        ids = asr.generate(f, max_new_tokens=220, max_length=None)
        outs.append(proc.batch_decode(ids, skip_special_tokens=True)[0])
    return ' '.join(outs)


def pieces(x):
    """the 30 s pieces transcribe() reads, in order"""
    out = []
    for s in range(0, len(x), 28 * SR):
        out.append(x[max(0, s - SR // 2): s + 28 * SR + SR // 2] if s else x[: 28 * SR + SR // 2])
    return out


@torch.inference_mode()
def transcribe_many(xs, bs=48):
    """transcribe() for many clips at once: same pieces, same greedy decoding, read in batches on the GPU"""
    jobs = [(i, j, p) for i, x in enumerate(xs) for j, p in enumerate(pieces(x))]
    jobs.sort(key=lambda t: len(t[2]))              # similar lengths together: a batch ends with its longest
    got = {}
    for b in range(0, len(jobs), bs):
        part = jobs[b:b + bs]
        f = proc([p for _, _, p in part], sampling_rate=SR, return_tensors='pt').input_features.to(dev, ASR_DT)
        ids = asr.generate(f, max_new_tokens=220, max_length=None)
        for (i, j, _), t in zip(part, proc.batch_decode(ids, skip_special_tokens=True)):
            got[(i, j)] = t
    return [' '.join(got[(i, j)] for j in range(len(pieces(x)))) for i, x in enumerate(xs)]


@torch.inference_mode()
def fit(x, tokens):
    parts, C, ctx = [], 30 * SR, 2 * SR        # 30 s windows: self-attention over a 3-minute ayah would not fit
    for s0 in range(0, len(x), C):
        a, b = max(0, s0 - ctx), min(len(x), s0 + C + ctx)
        e, _ = mms(torch.from_numpy(x[a:b])[None].to(dev))
        e = torch.log_softmax(e, -1)[0].float().cpu()
        f0 = (s0 - a) // 320
        parts.append(e[f0:f0 + min(C, len(x) - s0) // 320])
    e = torch.cat(parts)
    tg = torch.tensor([[IDX[c] for c in tokens]], dtype=torch.int32)
    if e.shape[0] < len(tokens) * 2:
        return 0.0
    ali, sc = torchaudio.functional.forced_align(e[None], tg, blank=0)
    sp = torchaudio.functional.merge_tokens(ali[0], sc[0].exp())
    return float(np.mean([s.score for s in sp]))


def edge_db(x, ms=40):
    n = int(SR * ms / 1000)
    p = lambda a: 10 * np.log10(float((a ** 2).mean()) + 1e-10)
    return p(x[:n]), p(x[-n:])


for s in (ONLY or range(1, 115)):
    cj = f'{W}/sd/cuts/{RID}/{s:03}.json'
    if not os.path.exists(cj):
        continue
    doc = json.load(open(cj, encoding='utf8'))
    thr, floor = doc['thr_db'], doc['floor_db']
    first, count = SURAS[s - 1][:2]
    keys = list(doc['spans'].keys())
    res = {}
    G = 96                                          # ayat read together
    for g0 in range(0, len(keys), G):
      grp = keys[g0:g0 + G]
      dec = [decode(f'{W}/src/sd_{RID}/cut/{s:03}{(0 if k == "bas" else int(k)):03}.mp3') for k in grp]
      hyps = transcribe_many([d[0] for d in dec])
      for k, (x, err), hyp in zip(grp, dec, hyps):
        n = 0 if k == 'bas' else int(k)
        text = TEXT[0] if k == 'bas' else TEXT[first + n - 1]
        a, b = edge_db(x)
        hyp = norm(hyp)
        ref = norm(text)
        rw, hw = ref.split(), hyp.split()
        prev_last = norm(TEXT[first + n - 2]).split()[-1] if n > 1 else None
        next_first = norm(TEXT[first + n]).split()[0] if 0 < n < count else (norm(TEXT[first]).split()[0] if n == 0 else None)
        cer = edlib.align(ref.replace(' ', ''), hyp.replace(' ', ''))['editDistance'] / max(1, len(ref.replace(' ', '')))
        r = {
            'sec': round(len(x) / SR, 2), 'edge_in': round(a - floor, 1), 'edge_out': round(b - floor, 1),
            'cer': round(cer, 3), 'hyp': hyp,
            'first_ok': bool(hw) and wdist(rw[0], hw[0]) <= 0.34, 'last_ok': bool(hw) and wdist(rw[-1], hw[-1]) <= 0.34,
            'fit': round(fit(x, sd_text.skeleton(text, (1, 1) if k == 'bas' else (s, n))), 3), 'decode_err': err[:120],
        }
        # a word of the neighbour ayah at the edge (only when it is not also this ayah's own edge word)
        if prev_last and hw and len(hw) > len(rw) and wdist(prev_last, hw[0]) <= 0.25 and wdist(rw[0], hw[0]) > 0.25:
            r['leak_prev'] = hw[0]
        if next_first and hw and len(hw) > len(rw) and wdist(next_first, hw[-1]) <= 0.25 and wdist(rw[-1], hw[-1]) > 0.25:
            r['leak_next'] = hw[-1]
        res[k] = r
    # what was left out before the first unit and after the last: read by the second model, for the review
    dropped = {}
    whole = None
    for side, (a, b) in (('head', (0, doc['spans'][keys[0]][0])), ('tail', (doc['spans'][keys[-1]][1], doc['seconds']))):
        if doc[side].get('dropped_voiced', 0) > 0.4:
            if whole is None:
                whole, _ = decode(f'{W}/sd/src/{RID}/{s:03}.mp3')
            seg = whole[int(a * SR): int(b * SR)]
            dropped[side] = {'from': round(a, 2), 'to': round(b, 2), 'voiced': doc[side]['dropped_voiced'], 'heard': norm(transcribe(seg)) if len(seg) > SR // 4 else ''}
    os.makedirs(f'{W}/sd/check/{RID}', exist_ok=True)
    json.dump({'sura': s, 'thr_over_floor': round(thr - floor, 1), 'dropped': dropped, 'files': res}, open(f'{W}/sd/check/{RID}/{s:03}.json', 'w', encoding='utf8'), ensure_ascii=False, indent=0)
    bad = sum(1 for r in res.values() if not (r['first_ok'] and r['last_ok']) or r['edge_in'] > thr - floor or r['edge_out'] > thr - floor or 'leak_prev' in r or 'leak_next' in r)
    print(RID, f'{s:03}', len(res), 'files,', bad, 'to look at', flush=True)
