import subprocess, sys, time, wave, numpy as np
t = np.arange(48000 * 60) / 48000; w = wave.open("tone.wav", "wb"); w.setparams((2, 2, 48000, 0, "NONE", "")); w.writeframes(np.repeat((9000 * np.sin(2 * np.pi * 440 * t)).astype(np.int16), 2).tobytes()); w.close()
play = lambda: subprocess.Popen([sys.executable, "-c", "import winsound;winsound.PlaySound('tone.wav',winsound.SND_FILENAME)"])
import soundcard as sc
def screc(m, before):
    p = play() if before else None; time.sleep(1.5 if before else 0)
    try:
        with m.recorder(samplerate=16000, channels=1, blocksize=1600) as r:
            if not before: r.record(numframes=8000); p = play()
            t0 = time.time(); x = np.concatenate([r.record(numframes=1600) for _ in range(40)]); return round(float(np.abs(x[-16000:]).max()), 3), round(time.time() - t0, 1)
    except Exception as e: return repr(e)
    finally:
        if p: p.kill()
for m in sc.all_microphones(include_loopback=True):
    for b in (True, False): print("soundcard", "loop" if m.isloopback else "mic", m.name, "play-first" if b else "rec-first", screc(m, b), flush=True)
import pyaudiowpatch as pa
P = pa.PyAudio()
api = P.get_host_api_info_by_type(pa.paWASAPI)["index"]
for i in range(P.get_device_count()):
    d = P.get_device_info_by_index(i)
    if d["hostApi"] != api or d["maxInputChannels"] < 1: continue
    for b in (True, False):
        buf = []; p = None
        def cb(data, n, ti, st): buf.append(np.frombuffer(data, np.int16)); return None, pa.paContinue
        try:
            if b: p = play(); time.sleep(1.5)
            s = P.open(format=pa.paInt16, channels=d["maxInputChannels"], rate=int(d["defaultSampleRate"]), input=True, input_device_index=i, frames_per_buffer=4800, stream_callback=cb)
            if not b: time.sleep(.5); p = play()
            time.sleep(4); s.stop_stream(); s.close(); x = np.concatenate(buf) if buf else np.zeros(1); r = (int(np.abs(x[-20000:].astype(int)).max()), len(x) // d["maxInputChannels"])
        except Exception as e: r = repr(e)
        finally:
            if p: p.kill()
        print("pyaudio", d["name"], d["maxInputChannels"], d["defaultSampleRate"], "loop" if d.get("isLoopbackDevice") else "mic", "play-first" if b else "rec-first", r, flush=True)
