"""Download the three Sudanese reciters' sura files from archive.org, each checked against the item's md5.
python sd_download.py <workDir>"""
import json, sys, os, re, hashlib, urllib.request, urllib.parse, time
W = sys.argv[1]
ITEMS = {'hajali': 'z250926_1526xxxs', 'taher': 'z_201904zzzzzzzzzzzzzzz15', 'halim': 'Abdualhaleem-Hussain'}
ONLY = sys.argv[2:]
for rid, item in ITEMS.items():
    if ONLY and rid not in ONLY: continue
    meta = json.load(open(f'{W}/sd/meta/{rid}.json', encoding='utf8'))
    out = f'{W}/sd/src/{rid}'; os.makedirs(out, exist_ok=True)
    files = [x for x in meta['files'] if x['name'].lower().endswith('.mp3') and x.get('source') == 'original']
    for x in files:
        s = int(re.match(r'(\d{3})', x['name']).group(1)); dst = f'{out}/{s:03}.mp3'
        if os.path.exists(dst) and hashlib.md5(open(dst, 'rb').read()).hexdigest() == x['md5']: continue
        url = f'https://archive.org/download/{item}/' + urllib.parse.quote(x['name'])
        for attempt in range(5):
            try:
                req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
                data = urllib.request.urlopen(req, timeout=120).read()
                if hashlib.md5(data).hexdigest() != x['md5']: raise ValueError('md5')
                open(dst, 'wb').write(data); break
            except Exception as e:
                print(rid, s, 'retry', attempt, e, flush=True); time.sleep(5 * (attempt + 1))
        else: print(rid, s, 'FAILED', flush=True)
    ok = sum(1 for s in range(1, 115) if os.path.exists(f'{out}/{s:03}.mp3'))
    print(rid, 'files', ok, flush=True)
