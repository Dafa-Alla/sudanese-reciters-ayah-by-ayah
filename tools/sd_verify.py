"""second-model check of given boundaries as they now stand: sd_verify.py <W> rid:s:ka|kb ..."""
import sys, json
sys.argv = [sys.argv[0], sys.argv[1], 'lib'] + sys.argv[2:]
exec(open(__file__.replace('sd_verify.py', 'sd_fix.py'), encoding='utf8').read().split("if CMD == 'read':")[0])
for it in sys.argv[3:]:
    rid, s, ab = it.split(':'); s = int(s); ka, kb = ab.split('|')
    sp = json.load(open(f'{W}/sd/cuts/{rid}/{s:03}.json', encoding='utf8'))['spans']
    x = audio(rid, s)
    a0, c = sp[ka]; b0, b1 = sp[kb]
    h = [norm(t) for t in hear([x[int(max(a0, c - 8) * SR):int(c * SR)], x[int(b0 * SR):int(min(b1, b0 + 8) * SR)]])]
    oa = find(norm(ayah(s, ka))[-K:], h[0][-(K + 30):])[0] <= 2
    ob = find(norm(ayah(s, kb))[:K], h[1][:K + 30])[0] <= 2
    print(rid, s, ab, 'A_end', oa, 'B_start', ob, '|', h[0][-25:], '/', h[1][:25], flush=True)
