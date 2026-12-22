"""Is it Hafs? Ayat where Hafs 'an 'Asim and ad-Duri 'an Abi 'Amr (the riwaya common in Sudan) differ in letters,
scored both ways by MMS forced alignment of the cut ayah file: the reading the reciter used fits better.

  venv/Scripts/python.exe tools/sd_riwaya.py <workDir> <rid> [...]
"""
import os, subprocess, sys
import numpy as np, torch, torchaudio

sys.path.insert(0, os.path.dirname(__file__))
import sd_text

W = sys.argv[1]
FF = os.environ.get('FFMPEG','ffmpeg')
TEXT = sd_text.load()
import json
SURAS = json.load(open(os.environ['QURAN_LAYOUT'], encoding='utf8'))['S']
b = torchaudio.pipelines.MMS_FA
m = b.get_model(with_star=False).cuda().eval()
IDX = {c: i for i, c in enumerate(b.get_labels(star=None))}
# (sura, ayah, Hafs word skeleton, Duri word skeleton)
TESTS = [(1, 4, 'malk', 'mlk'), (2, 9, "wmaykhd'wn", "wmaykhad'wn"), (2, 259, 'nnshzha', 'nnshrha'), (3, 146, 'qatl', 'qtl'), (20, 63, 'hathan', 'hathyn')]


def score(x, tokens):
    with torch.inference_mode():
        e, _ = m(torch.from_numpy(x)[None].cuda())
    e = torch.log_softmax(e, -1)[0].float().cpu()
    tg = torch.tensor([[IDX[c] for c in tokens]], dtype=torch.int32)
    ali, sc = torchaudio.functional.forced_align(e[None], tg, blank=0)
    return float(sc[0].sum())     # total log-probability of the best path


for rid in sys.argv[2:]:
    for s, n, hafs, duri in TESTS:
        path = f'{W}/src/sd_{rid}/cut/{s:03}{n:03}.mp3'
        if not os.path.exists(path):
            print(rid, f'{s}:{n}', 'no file'); continue
        x = np.frombuffer(subprocess.run([FF, '-v', 'error', '-i', path, '-ac', '1', '-ar', '16000', '-f', 'f32le', '-'], capture_output=True).stdout, np.float32).copy()
        sk = sd_text.skeleton(TEXT[SURAS[s - 1][0] + n - 1], (s, n))
        assert hafs in sk, (s, n, hafs, sk)
        a, d = score(x, sk), score(x, sk.replace(hafs, duri, 1))
        print(rid, f'{s}:{n}', 'Hafs' if a > d else 'DURI', round(a - d, 1), flush=True)
