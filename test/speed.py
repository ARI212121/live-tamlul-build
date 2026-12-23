"""מהירות פענוח: python speed.py threads wav model..."""
import sys, time, wave, numpy as np, transcribe_cpp as T
x = np.frombuffer(wave.open(sys.argv[2]).readframes(16000 * 10), np.int16).astype(np.float32) / 32768
for m in sys.argv[3:]:
    with T.Model(m, backend="cpu") as M, M.session(n_threads=int(sys.argv[1])) as s:
        s.run(x[:16000]); t = [];
        for _ in range(3): a = time.perf_counter(); s.run(x); t.append(time.perf_counter() - a)
        print("SPEED", m, "x realtime", round(10 / min(t), 2), flush=True)
