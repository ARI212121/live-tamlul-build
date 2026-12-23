"""מדידה: תמלול חי מדומה (שעון מדומה: זמן הפענוח האמיתי נספר) -> טקסט, עיכוב ומהירות. python bench.py model out threads wav..."""
import sys, os, json, time, wave, statistics as S; sys.path.insert(0, ".")
import numpy as np, core
def sim(L, x):
    """שעון מדומה: אחרי כל פענוח השמע מתקדם בזמן שהפענוח לקח בפועל"""
    L.reset(); ev = []; clock = 0.0; seen = 0.0; T = len(x) / core.SR; L.on_text = lambda f, p: ev.append((f, p))
    first = {}; fin = []; txt = ""
    while True:
        clock = max(clock, min(T, seen + core.STEP)); now = min(T, clock); last = now >= T
        cut = min(now, L.done + core.MAXNEW); full = cut == now; s0 = max(0, L.done - core.CTX); t = time.perf_counter(); d0 = L.done
        L._step(x[int(s0 * 16000):int(cut * 16000)], s0, cut, last and full); clock += time.perf_counter() - t; f, p = ev[-1]; txt += f
        if f: fin.append(clock - (d0 + L.done) / 2)
        first[round(cut, 2)] = clock - cut
        if full: seen = now
        if last and full: return txt, fin, list(first.values()), L.stats
if __name__ == "__main__":
    m, out, th = sys.argv[1], sys.argv[2], int(sys.argv[3]); core.TAIL, core.CTX = float(os.environ.get("TAIL", core.TAIL)), float(os.environ.get("CTX", core.CTX)); L = core.Live(m, None, threads=th); R = {}
    for f in sys.argv[4:]:
        x = np.frombuffer(wave.open(f).readframes(10**9), np.int16)[:16000 * int(os.environ.get("SEC", 130))].astype(np.float32) / 32768
        t, fin, shown, st = sim(L, x); sp = sum(a for a, _ in st) / sum(b for _, b in st); R[f] = dict(text=t, words=L.log, sec=len(x) / 16000, final_lag=S.median(fin), shown_lag=S.median(shown), shown_max=max(shown), speed=sp, n=len(st))
        print(f, {k: v if isinstance(v, int) else round(v, 2) for k, v in R[f].items() if k not in ("text", "words")}, flush=True)
    json.dump(R, open(out, "w", encoding="utf-8"), ensure_ascii=False)
