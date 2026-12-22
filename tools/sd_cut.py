"""Write one MP3 per ayah (and SSS000.mp3 for the basmala) from the cuts sd_align.py chose.

  python tools/sd_cut.py <workDir> <rid> [sura ...]

<work>/sd/cuts/<rid>/SSS.json + <work>/sd/src/<rid>/SSS.mp3  ->  <work>/src/sd_<rid>/cut/SSSAAA.mp3
The sura is decoded once (22050 Hz stereo, the format of the other reciters), each span is encoded by itself
(64 kbps, with the LAME frame that tells players where the sound truly begins and ends, as resplit.mjs does),
with a 3 ms fade at both ends so no click is made; every cut is in a silence or flagged.
"""
import json, os, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
import numpy as np

W, RID = sys.argv[1], sys.argv[2]
ONLY = [int(x) for x in sys.argv[3:]]
FF = os.environ.get('FFMPEG','ffmpeg')
RATE, KBPS = 22050, 64
OUT = f'{W}/src/sd_{RID}/cut'
os.makedirs(OUT, exist_ok=True)
FADE = int(0.003 * RATE)


def encode(pcm, path):
    r = subprocess.run([FF, '-v', 'error', '-y', '-f', 's16le', '-ar', str(RATE), '-ac', '2', '-i', '-', '-c:a', 'libmp3lame', '-b:a', f'{KBPS}k',
                        '-map_metadata', '-1', '-id3v2_version', '0', '-write_id3v1', '0', path], input=pcm.tobytes(), capture_output=True)
    if r.returncode or r.stderr.strip():
        raise RuntimeError(f'{path}: {r.stderr.decode()[:200]}')


for s in (ONLY or range(1, 115)):
    cj = f'{W}/sd/cuts/{RID}/{s:03}.json'
    if not os.path.exists(cj):
        print(RID, s, 'no cuts'); continue
    doc = json.load(open(cj, encoding='utf8'))
    raw = f'{W}/sd/tmp_{RID}.raw'
    r = subprocess.run([FF, '-v', 'error', '-y', '-i', f'{W}/sd/src/{RID}/{s:03}.mp3', '-ar', str(RATE), '-ac', '2', '-f', 's16le', raw], capture_output=True)
    if r.returncode:
        raise RuntimeError(r.stderr.decode()[:300])
    pcm = np.memmap(raw, np.int16, 'r').reshape(-1, 2)
    jobs = []
    for k, (a, b) in doc['spans'].items():
        name = f'{s:03}000.mp3' if k == 'bas' else f'{s:03}{int(k):03}.mp3'
        i, j = int(round(a * RATE)), int(round(b * RATE))
        clip = np.array(pcm[i:j], np.float32)
        ramp = np.linspace(0, 1, FADE, dtype=np.float32)[:, None]
        clip[:FADE] *= ramp[:len(clip[:FADE])]
        clip[-FADE:] *= ramp[::-1][-len(clip[-FADE:]):]
        jobs.append((clip.round().astype(np.int16), f'{OUT}/{name}'))
    with ThreadPoolExecutor(8) as ex:
        list(ex.map(lambda j: encode(*j), jobs))
    del pcm
    os.remove(raw)
    print(RID, f'{s:03}', len(jobs), 'files', flush=True)
