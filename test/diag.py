import threading, time, numpy as np, soundcard as sc
print("default speaker", sc.default_speaker(), "| default mic", sc.default_microphone())
t = np.arange(16000 * 4) / 16000; tone = (.4 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
for sp in sc.all_speakers():
    print("PLAY", sp.name, sp.channels, sp.id == sc.default_speaker().id); res = {}
    def rec(m):
        try:
            with m.recorder(samplerate=16000, channels=1, blocksize=1600) as r: x = np.concatenate([r.record(numframes=1600) for _ in range(30)]); res[("loop " if m.isloopback else "mic ") + m.name] = (round(float(np.abs(x).max()), 3), x.shape)
        except Exception as e: res[m.name] = repr(e)
    T = [threading.Thread(target=rec, args=(m,)) for m in sc.all_microphones(include_loopback=True)]; [x.start() for x in T]; time.sleep(.5); t0 = time.time()
    try: sp.play(tone, samplerate=16000)
    except Exception as e: print("play err", repr(e))
    print("played", round(time.time() - t0, 2)); [x.join() for x in T]
    for k, v in res.items(): print("   ", k, v)
