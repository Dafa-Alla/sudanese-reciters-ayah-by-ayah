"""Is a letter cut at either end of a file?  The letter model (MMS) is forced to place every letter of the ayah
in the file; where it places the first and the last letter, and how sure it is, shows whether they are whole.

  clipped end    the last letter ends within 40 ms of the file end and the model is unsure of it (< 0.35),
                 or the model is very unsure of it (< 0.15)
  clipped start  the same for the first letter at the file start
  (a letter that ends right at the edge but is read with confidence is a whole letter followed by no pause)

  python tools/sd_letters.py <workDir> <rid> [sura ...]   -> sd/letters/<rid>/SSS.json, and a summary line
"""
import json, os, subprocess, sys
import numpy as np, torch, torchaudio

sys.path.insert(0, os.path.dirname(__file__))
import sd_text

W, RID = sys.argv[1], sys.argv[2]
ONLY = [int(x) for x in sys.argv[3:]]
FF = os.environ.get('FFMPEG','ffmpeg')
SR, HOP = 16000, 320
EDGE, UNSURE, VERY = 2, 0.35, 0.15            # frames (20 ms each), scores
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
TEXT = sd_text.load()
SURAS = json.load(open(os.environ['QURAN_LAYOUT'], encoding='utf8'))['S']
bundle = torchaudio.pipelines.MMS_FA
mms = bundle.get_model(with_star=False).to(dev).eval()
IDX = {c: i for i, c in enumerate(bundle.get_labels(star=None))}


def decode(path):
    r = subprocess.run([FF, '-v', 'error', '-i', path, '-ac', '1', '-ar', str(SR), '-f', 'f32le', '-'], capture_output=True)
    return np.frombuffer(r.stdout, np.float32).copy()


@torch.inference_mode()
def spans(x, tokens):
    parts, C, ctx = [], 30 * SR, 2 * SR
    for s0 in range(0, len(x), C):
        a, b = max(0, s0 - ctx), min(len(x), s0 + C + ctx)
        e, _ = mms(torch.from_numpy(x[a:b])[None].to(dev))
        e = torch.log_softmax(e, -1)[0].float().cpu()
        f0 = (s0 - a) // HOP
        parts.append(e[f0:f0 + min(C, len(x) - s0) // HOP])
    e = torch.cat(parts)
    if e.shape[0] < len(tokens) * 2:
        return e.shape[0], None
    tg = torch.tensor([[IDX[c] for c in tokens]], dtype=torch.int32)
    ali, sc = torchaudio.functional.forced_align(e[None], tg, blank=0)
    return e.shape[0], torchaudio.functional.merge_tokens(ali[0], sc[0].exp())


tot = {'files': 0, 'clipped_end': 0, 'clipped_start': 0, 'too_short': 0}
for s in (ONLY or range(1, 115)):
    cj = f'{W}/sd/cuts/{RID}/{s:03}.json'
    if not os.path.exists(cj):
        continue
    first = SURAS[s - 1][0]
    out = {}
    for k in json.load(open(cj, encoding='utf8'))['spans']:
        n = 0 if k == 'bas' else int(k)
        text = TEXT[0] if k == 'bas' else TEXT[first + n - 1]
        x = decode(f'{W}/src/sd_{RID}/cut/{s:03}{n:03}.mp3')
        toks = sd_text.skeleton(text, (1, 1) if k == 'bas' else (s, n))
        T, sp = spans(x, toks)
        tot['files'] += 1
        if sp is None:
            out[k] = {'frames': T, 'too_short': True}; tot['too_short'] += 1; continue
        f, l = sp[0], sp[-1]
        r = {'frames': T, 'first': [f.start, f.end, round(f.score, 3)], 'last': [l.start, l.end, round(l.score, 3)],
             'first_gap_ms': f.start * 20, 'last_gap_ms': (T - l.end) * 20}
        r['clipped_start'] = (f.start <= EDGE and f.score < UNSURE) or f.score < VERY
        r['clipped_end'] = (T - l.end <= EDGE and l.score < UNSURE) or l.score < VERY
        tot['clipped_start'] += r['clipped_start']; tot['clipped_end'] += r['clipped_end']
        out[k] = r
    os.makedirs(f'{W}/sd/letters/{RID}', exist_ok=True)
    json.dump(out, open(f'{W}/sd/letters/{RID}/{s:03}.json', 'w', encoding='utf8'), indent=0)
    bad = [k for k, r in out.items() if r.get('clipped_start') or r.get('clipped_end') or r.get('too_short')]
    if bad:
        print(RID, f'{s:03}', 'suspect', bad, flush=True)
print(RID, 'letters', tot, flush=True)
