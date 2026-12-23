"""מנוע תמלול חי: חלון נע עם הקשר לאחור. מילה הופכת לסופית כשהיא רחוקה מספיק מסוף השמע, או אחרי הפסקה בדיבור."""
import threading, time, re
import numpy as np

SR = 16000
CTX = 8.0      # שניות הקשר לפני הטקסט החדש
TAIL = 2.0     # מילים קרובות מזה לסוף השמע עוד עשויות להשתנות
PAUSE = 0.9    # שתיקה שאחריה הכול סופי
STEP = 0.6     # שמע חדש מזערי בין פענוחים
MAXNEW = 20.0  # לכל היותר שמע חדש בפענוח אחד (מחשב איטי / פיגור)
PARA = 2.5     # הפסקה שפותחת שורה חדשה


def words_of(tokens):
    """אותיות עם זמנים -> [(מילה, התחלה, סוף)] בשניות"""
    out, w, a, b = [], "", 0, 0
    for t in tokens:
        if t.text.strip() == "":
            if w: out.append((w, a, b))
            w = ""
            continue
        if not w: a = t.t0_ms / 1000
        w += t.text; b = t.t1_ms / 1000
    if w: out.append((w, a, b))
    return out


class Live:
    """feed(שמע) מכל תהליכון; on_text(סופי_חדש, זמני) נקרא מתהליכון הפענוח"""

    def __init__(self, model_path, on_text, threads=0, on_error=None):
        import transcribe_cpp as T
        self.model = T.Model(str(model_path), backend="cpu"); self.sess = self.model.session(n_threads=threads)
        self.on_text, self.on_error = on_text, on_error
        self.cv = threading.Condition(); self.lag = 0.0; self.th = None; self.reset()

    def reset(self):
        self.buf = np.zeros(0, np.float32); self.base = 0; self.done = 0.0; self.last_end = None
        self.stopping = False; self.stats = []; self.log = []

    def start(self):
        self.reset(); self.th = threading.Thread(target=self._loop, daemon=True); self.th.start()

    def feed(self, x):
        with self.cv: self.buf = np.concatenate([self.buf, np.asarray(x, np.float32)]); self.cv.notify()

    def stop(self):
        with self.cv: self.stopping = True; self.cv.notify()
        if self.th: self.th.join()

    def close(self):
        self.sess.close(); self.model.close()

    def _loop(self):
        seen = 0
        try:
            while True:
                with self.cv:
                    self.cv.wait_for(lambda: self.stopping or self.base + len(self.buf) - seen >= STEP * SR)
                    end = self.base + len(self.buf); last = self.stopping
                    cut = min(end, int((self.done + MAXNEW) * SR)); full = cut == end
                    s0 = max(self.base, int((self.done - CTX) * SR)); x = self.buf[s0 - self.base:cut - self.base].copy()
                self._step(x, s0 / SR, cut / SR, last and full); seen = end if full else seen
                with self.cv:
                    keep = max(self.base, int((self.done - CTX) * SR)); self.buf = self.buf[keep - self.base:]; self.base = keep
                    self.lag = (self.base + len(self.buf)) / SR - cut / SR
                if last and full: return
        except Exception as e:
            if self.on_error: self.on_error(e)
            else: raise

    def _step(self, x, t0, now, flush):
        if len(x) < SR // 4:
            if flush: self.on_text("", "")
            return
        t = time.perf_counter(); pad = np.zeros(int(.3 * SR), np.float32)
        r = self.sess.run(np.concatenate([x, pad]), timestamps="token")
        W = [(w, a + t0, b + t0) for w, a, b in words_of(r.tokens)]; W = [w for w in W if (w[1] + w[2]) / 2 > self.done]
        self.stats.append((len(x) / SR, time.perf_counter() - t))
        if not W:
            self.done = max(self.done, now - TAIL); self.on_text("", ""); return
        n = len(W) if flush or now - W[-1][2] >= PAUSE else sum(b < now - TAIL for _, _, b in W)
        out = ""
        for w, a, b in W[:n]:
            if self.last_end is not None: out += "\n" if a - self.last_end >= PARA else " "
            out += w; self.last_end = b
        if n: self.done = (W[n - 1][2] + W[n][1]) / 2 if n < len(W) else W[-1][2] + .05
        self.log += W[:n]
        self.on_text(out, " ".join(w for w, _, _ in W[n:]))
