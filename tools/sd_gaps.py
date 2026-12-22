"""silence at each cut: the longest run of frames under floor+6 dB within ±0.4 s, and the quietest level. sd_gaps.py <W> rid s"""
import sys, json
sys.argv = [sys.argv[0], sys.argv[1], 'lib'] + sys.argv[2:]
exec(open(__file__.replace('sd_gaps.py', 'sd_fix.py'), encoding='utf8').read().split("if CMD == 'read':")[0])
rid, s = sys.argv[3], int(sys.argv[4])
d = json.load(open(f'{W}/sd/cuts/{rid}/{s:03}.json', encoding='utf8')); sp = d['spans']; x = audio(rid, s)
ks = list(sp)
for a, b in zip(ks, ks[1:]):
    c = sp[a][1]; i = int(c * SR); e = env_of(x[max(0, i - 6400):i + 6400]) - d['floor_db']
    q = e < 6; run = best = 0
    for v in q:
        run = run + 1 if v else 0; best = max(best, run)
    print(f'{a}|{b} cut {c:.2f} quiet-run {best * 10} ms, min {e.min():.1f} dB, thr {d["thr_db"] - d["floor_db"]:.1f}')
