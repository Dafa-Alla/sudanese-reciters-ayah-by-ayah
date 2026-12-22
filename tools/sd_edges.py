"""Edge judgement from the second model's reading (sd_check 'hyp'), letter by letter, robust to its two habits:
it splits words the Mushaf joins (يا ايها for يٰأيها) and it adds an echo of the last syllables on the
trailing silence (قدير ذير). Spaces are ignored; the dagger alef counts as alef.

 start_ok  the first 8 letters of the ayah are found at the start of the reading (<= 2 letters differ)
 end_ok    the last 8 letters of the ayah are found at the end of the reading (<= 2 letters differ)
 leak_prev reading has letters before the ayah's start that match the previous ayah's last letters
 leak_next reading has letters after the ayah's end that match the next ayah's first letters

  python tools/sd_edges.py <workDir> <rid>    -> adds 'edges' to each sd/check/<rid>/SSS.json
"""
import json, os, re, sys
import edlib

TEXT = open(os.environ['QURAN_TEXT'], encoding='utf8').read().rstrip('\n').split('\n')
SURAS = json.load(open(os.environ['QURAN_LAYOUT'], encoding='utf8'))['S']
DIAC = re.compile('[\u064b-\u065f\u06d6-\u06ed\u0640]')
K = 8


def norm(t):
    t = t.replace('\u0670', 'ا')
    t = DIAC.sub('', t)
    for a, b in (('ٱ', 'ا'), ('أ', 'ا'), ('إ', 'ا'), ('آ', 'ا'), ('ى', 'ي'), ('ة', 'ه'), ('ؤ', 'و'), ('ئ', 'ي'), ('ء', '')):
        t = t.replace(a, b)
    t = re.sub('[^\u0621-\u064a]', '', t)
    t = re.sub('اا+', 'ا', t)          # يٰأيها -> ياايها -> يايها, as the reading writes it either way
    return t


def find(needle, hay):
    """best place of needle inside hay: (distance, start, end)"""
    if not hay:
        return len(needle), 0, 0
    r = edlib.align(needle, hay, mode='HW', task='locations')
    s, e = r['locations'][0]
    return r['editDistance'], s, e + 1


def judge(ref, hyp, prev, nxt):
    out = {}
    head, tail = ref[:K], ref[-K:]
    d, s, _ = find(head, hyp[:K + 30])
    out['start_ok'] = d <= 2
    lead = hyp[:s]
    d2, _, e = find(tail, hyp[-(K + 30):])
    off = max(0, len(hyp) - (K + 30))
    out['end_ok'] = d2 <= 2
    trail = hyp[off + e:]
    if prev and len(lead) >= 3:
        dl, _, _ = find(lead[-min(len(lead), K):], prev[-(K + 6):])
        if dl <= max(1, len(lead[-K:]) // 4):
            out['leak_prev'] = lead
    if nxt and len(trail) >= 3:
        dn, _, _ = find(trail[:min(len(trail), K)], nxt[:K + 6])
        # an echo of the ayah's own end is not a leak
        de, _, _ = find(trail[:min(len(trail), K)], ref[-(K + 6):])
        if dn <= max(1, len(trail[:K]) // 4) and dn < de:
            out['leak_next'] = trail
    return out


if __name__ == '__main__':
    W, RID = sys.argv[1], sys.argv[2]
    for s in range(1, 115):
        p = f'{W}/sd/check/{RID}/{s:03}.json'
        if not os.path.exists(p):
            continue
        d = json.load(open(p, encoding='utf8'))
        first, count = SURAS[s - 1][:2]
        for k, r in d['files'].items():
            n = 0 if k == 'bas' else int(k)
            ref = norm(TEXT[0] if k == 'bas' else TEXT[first + n - 1])
            prev = norm(TEXT[first + n - 2]) if n > 1 else (norm(TEXT[0]) if n == 1 and s not in (1, 9) else None)
            nxt = norm(TEXT[first + n]) if 0 < n < count else (norm(TEXT[first]) if n == 0 else None)
            r['edges'] = judge(ref, norm(r['hyp']), prev, nxt)
        json.dump(d, open(p, 'w', encoding='utf8'), ensure_ascii=False, indent=0)
    print(RID, 'edges done')
