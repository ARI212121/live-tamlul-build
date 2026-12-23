# תמלול חי – חלון קטן שמציג את הדיבור בכתב בזמן אמת
import sys, os, queue, threading, time, glob, datetime
from pathlib import Path
from PySide6 import QtCore, QtGui, QtWidgets as W
import numpy as np

HERE = Path(sys.executable if getattr(sys, "frozen", False) else __file__).resolve().parent
NAME = "תמלול חי"
STYLE = """
QWidget{font-family:'Segoe UI',Arial;font-size:15px;color:#1c2733;background:#f5f3ee}
QTextEdit{background:#fffdf8;border:1px solid #d9d3c5;border-radius:8px;padding:14px}
QPushButton,QComboBox{background:#fff;border:1px solid #c9c2b2;border-radius:6px;padding:7px 14px}
QPushButton:hover{background:#efeadd} QPushButton:disabled{color:#a8a39a}
QComboBox QAbstractItemView{background:#fff}
QPushButton#go{background:#1f5f4a;color:#fff;border:0;font-weight:bold;padding:9px 26px}
QPushButton#go[on="1"]{background:#a63a2b} QPushButton#go:disabled{background:#9fb3ab}
QProgressBar{border:1px solid #c9c2b2;border-radius:4px;background:#fff;max-height:10px}
QProgressBar::chunk{background:#4d9a7e;border-radius:3px}
"""


def find_model():
    dirs = [HERE, HERE / "model", Path(os.environ.get("APPDATA", "")) / "com.pais.handy" / "models", Path.home() / "Downloads"]
    for d in dirs:
        g = sorted(d.glob("torah-light*.gguf"), key=lambda p: ("v2" not in p.name, "Q8" not in p.name, p.name))
        if g: return g[0]


class Audio(threading.Thread):
    """כל העבודה מול כרטיס הקול בתהליכון אחד, כדי לא להתנגש בחלון"""

    def __init__(self, sig):
        super().__init__(daemon=True); self.sig = sig; self.q = queue.Queue(); self.on = threading.Event(); self.feed = None

    def run(self):
        while True:
            cmd, arg = self.q.get()
            try:
                import soundcard as sc
                if cmd == "list":
                    out = []
                    try: dm = sc.default_microphone().id
                    except Exception: dm = None
                    try: ds = sc.default_speaker().id
                    except Exception: ds = None
                    for m in sc.all_microphones(include_loopback=True):
                        lb = bool(m.isloopback); out.append((("צליל המחשב – " if lb else "מיקרופון – ") + m.name, m.id, lb, m.id == (ds if lb else dm)))
                    out.sort(key=lambda d: (d[2], not d[3])); self.sig.devices.emit(out)
                elif cmd == "rec":
                    mic = sc.get_microphone(arg, include_loopback=True)
                    with mic.recorder(samplerate=16000, channels=1, blocksize=1600) as r:
                        self.sig.status.emit("מקשיב…")
                        while self.on.is_set():
                            x = r.record(numframes=1600)
                            x = x.mean(axis=1) if x.ndim > 1 else x
                            self.feed(x); self.sig.level.emit(float(np.abs(x).max()) if len(x) else 0.0)
            except Exception as e:
                self.on.clear()
                if cmd == "list": self.sig.devices.emit([])
                else: self.sig.failed.emit("לא ניתן להקליט מהמקור שנבחר. בדוק שהוא מחובר ושל-Windows יש הרשאה למיקרופון.\n\nפרטים: " + str(e))
            if cmd == "rec": self.sig.ended.emit()


class Sig(QtCore.QObject):
    devices = QtCore.Signal(list); status = QtCore.Signal(str); level = QtCore.Signal(float); failed = QtCore.Signal(str)
    ended = QtCore.Signal(); text = QtCore.Signal(str, str); loaded = QtCore.Signal(object); finished = QtCore.Signal()


class Win(W.QWidget):
    def __init__(self):
        super().__init__(); self.setWindowTitle(NAME); self.resize(820, 560); self.live = None; self.running = False; self.tail = 0; self.file = None
        self.sig = Sig(); s = self.sig
        s.devices.connect(self.set_devices); s.status.connect(self.say); s.level.connect(self.set_level); s.failed.connect(self.fail)
        s.ended.connect(self.rec_ended); s.text.connect(self.add); s.loaded.connect(self.loaded); s.finished.connect(self.done)
        self.src = W.QComboBox(); self.src.setMinimumWidth(300); self.src.addItem("מחפש מיקרופונים…")
        self.ref = W.QPushButton("רענון"); self.ref.setToolTip("חיפוש מחדש של מיקרופונים"); self.ref.clicked.connect(lambda: self.audio.q.put(("list", None)))
        self.go = W.QPushButton("התחל"); self.go.setObjectName("go"); self.go.setMinimumWidth(110); self.go.setEnabled(False); self.go.clicked.connect(self.toggle)
        self.lv = W.QProgressBar(); self.lv.setRange(0, 100); self.lv.setTextVisible(False); self.lv.setFixedWidth(90); self.lv.setToolTip("עוצמת הקול")
        top = W.QHBoxLayout(); top.addWidget(self.go); top.addWidget(self.src, 1); top.addWidget(self.ref); top.addWidget(self.lv)
        self.ed = W.QTextEdit(); self.ed.setAcceptRichText(False); self.ed.setReadOnly(True); self.ed.setUndoRedoEnabled(False)
        o = self.ed.document().defaultTextOption(); o.setTextDirection(QtCore.Qt.RightToLeft); self.ed.document().setDefaultTextOption(o); self.ed.setPlaceholderText("בחר מיקרופון או צליל המחשב, ולחץ התחל. הטקסט יופיע כאן תוך כדי הדיבור.")
        self.size = int(QtCore.QSettings("ktav", "live").value("size", 20)); self.set_size(0)
        bot = W.QHBoxLayout(); self.st = W.QLabel("טוען את המודל…"); bot.addWidget(self.st, 1)
        self.top = W.QCheckBox("תמיד למעלה"); self.top.toggled.connect(self.on_top); bot.addWidget(self.top)
        for t, f in (("א+", lambda: self.set_size(2)), ("א-", lambda: self.set_size(-2)), ("העתק", self.copy), ("שמור", self.save), ("נקה", self.clear)):
            b = W.QPushButton(t); b.clicked.connect(f); bot.addWidget(b)
            if t == "נקה": self.clr = b
        l = W.QVBoxLayout(self); l.setContentsMargins(14, 14, 14, 12); l.setSpacing(10); l.addLayout(top); l.addWidget(self.ed, 1); l.addLayout(bot)
        self.audio = Audio(self.sig); self.audio.start(); self.audio.q.put(("list", None)); QtCore.QTimer.singleShot(100, self.load)

    def load(self):
        p = find_model()
        if not p:
            f, _ = W.QFileDialog.getOpenFileName(self, "בחר את קובץ המודל (torah-light)", str(Path.home() / "Downloads"), "מודל (*.gguf)")
            if not f: self.say("לא נבחר קובץ מודל. סגור ופתח שוב כדי לבחור."); return
            p = f
        def job():
            try:
                from core import Live
                n = os.cpu_count() or 4; L = Live(p, self.sig.text.emit, threads=max(2, min(6, n // 2)), on_error=lambda e: self.sig.failed.emit("התמלול נעצר בגלל שגיאה.\n\nפרטים: " + str(e)))
                L.sess.run(np.zeros(16000, np.float32)); self.sig.loaded.emit(L)
            except Exception as e: self.sig.loaded.emit(e)
        threading.Thread(target=job, daemon=True).start()

    def loaded(self, x):
        if isinstance(x, Exception): self.say("טעינת המודל נכשלה"); return self.fail("טעינת המודל נכשלה.\n\nפרטים: " + str(x))
        self.live = x; self.say("מוכן"); self.go.setEnabled(self.src.currentData() is not None)

    def set_devices(self, d):
        if self.running: return
        self.src.clear()
        for t, i, _, _ in d: self.src.addItem(t, i)
        if not d: self.src.addItem("לא נמצא מיקרופון")
        self.go.setEnabled(bool(d) and self.live is not None)

    def toggle(self):
        if self.running: self.go.setEnabled(False); self.say("מסיים…"); self.audio.on.clear(); return
        self.begin(); self.audio.feed = self.live.feed; self.audio.on.set(); self.audio.q.put(("rec", self.src.currentData()))

    def begin(self):
        self.running = True; self.ed.setReadOnly(True); self.look()
        c = self.ed.textCursor(); c.movePosition(QtGui.QTextCursor.End)
        if self.ed.toPlainText().strip(): c.insertText("\n")
        self.tail = c.position()
        if not self.file:
            try:
                d = Path(QtCore.QStandardPaths.writableLocation(QtCore.QStandardPaths.DocumentsLocation)) / NAME; d.mkdir(parents=True, exist_ok=True)
                self.file = d / (datetime.datetime.now().strftime("%Y-%m-%d %H-%M-%S") + ".txt")
            except Exception: self.file = None
        self.say("מתחיל…"); self.live.start()

    def rec_ended(self):
        threading.Thread(target=lambda: (self.live.stop(), self.sig.finished.emit()), daemon=True).start()

    def done(self):
        self.running = False; self.ed.setReadOnly(False); self.look(); self.set_level(0); self.go.setEnabled(True); self.autosave()
        self.say("נעצר. נשמר במסמכים, בתיקייה «" + NAME + "»" if self.file else "נעצר")

    def look(self):
        self.go.setText("עצור" if self.running else "התחל"); self.go.setProperty("on", "1" if self.running else "0"); self.go.style().unpolish(self.go); self.go.style().polish(self.go)
        self.src.setEnabled(not self.running); self.ref.setEnabled(not self.running); self.clr.setEnabled(not self.running)

    def add(self, final, partial):
        b = self.ed.verticalScrollBar(); stick = b.value() >= b.maximum() - 30
        c = QtGui.QTextCursor(self.ed.document()); c.setPosition(self.tail); c.movePosition(QtGui.QTextCursor.End, QtGui.QTextCursor.KeepAnchor); c.removeSelectedText()
        f = QtGui.QTextCharFormat(); f.setForeground(QtGui.QColor("#1c2733"))
        c.insertText(final, f); self.tail = c.position()
        if partial: f.setForeground(QtGui.QColor("#9a948a")); c.insertText(" " + partial, f)
        if stick: b.setValue(b.maximum())
        if final: self.autosave()
        if self.running and self.audio.on.is_set(): self.say("מקשיב…" if self.live.lag < 6 else "המחשב מפגר בכ-%d שניות; הטקסט ימשיך להופיע" % self.live.lag)

    def autosave(self):
        if self.file and self.ed.toPlainText().strip():
            try: self.file.write_text(self.ed.toPlainText(), encoding="utf-8-sig")
            except Exception: pass

    def save(self):
        f, _ = W.QFileDialog.getSaveFileName(self, "שמירת התמלול", str(Path.home() / "Desktop" / "תמלול.txt"), "קובץ טקסט (*.txt)")
        if f:
            try: Path(f).write_text(self.ed.toPlainText(), encoding="utf-8-sig"); self.say("נשמר")
            except Exception as e: self.fail("השמירה נכשלה: " + str(e))

    def copy(self): W.QApplication.clipboard().setText(self.ed.toPlainText()); self.say("הועתק") if not self.running else None
    def clear(self): self.autosave(); self.ed.clear(); self.file = None; self.tail = 0; self.say("מוכן")
    def say(self, t): self.st.setText(t)
    def set_level(self, v): self.lv.setValue(int(100 * min(1, v ** .5)))
    def fail(self, t): W.QMessageBox.warning(self, NAME, t)
    def set_size(self, d):
        self.size = max(12, min(48, self.size + d)); self.ed.setStyleSheet("font-size:%dpx" % self.size); QtCore.QSettings("ktav", "live").setValue("size", self.size)
    def on_top(self, v): self.setWindowFlag(QtCore.Qt.WindowStaysOnTopHint, v); self.show()

    def closeEvent(self, e):
        if self.running: self.audio.on.clear(); QtCore.QThread.msleep(200); self.live.stop(); W.QApplication.processEvents()
        self.autosave(); e.accept()


def main():
    a = W.QApplication(sys.argv); a.setLayoutDirection(QtCore.Qt.RightToLeft); a.setStyle("Fusion"); a.setStyleSheet(STYLE); w = Win(); w.show()
    if "--selftest" in sys.argv:   # בדיקה אוטומטית: מזין קובץ wav בקצב אמיתי, מצלם את החלון ושומר תוצאות
        import wave, json, traceback; i = sys.argv.index("--selftest"); wav, out = sys.argv[i + 1:i + 3]; errs = []; w.fail = lambda t: errs.append(t); snaps = []
        def feeder():
            x = np.frombuffer(wave.open(wav).readframes(10**9), np.int16).astype(np.float32) / 32768
            t = time.time()
            for k in range(0, len(x), 1600): w.live.feed(x[k:k + 1600]); time.sleep(max(0, t + (k + 1600) / 16000 - time.time()))
            w.audio.on.clear(); w.sig.ended.emit()
        def go(L):
            if isinstance(L, Exception): return fin()
            if "--loopback" in sys.argv: return wait_dev(0)
            w.begin(); w.audio.on.set(); threading.Thread(target=feeder, daemon=True).start(); QtCore.QTimer.singleShot(15000, lambda: w.grab().save(out + "_live.png"))
        def wait_dev(n):   # הקלטה אמיתית של צליל המחשב, דרך הכפתורים
            k = next((k for k in range(w.src.count()) if w.src.itemText(k).startswith("צליל")), None)
            if k is None: return QtCore.QTimer.singleShot(1000, lambda: wait_dev(n + 1)) if n < 15 else fin()
            w.src.setCurrentIndex(k); w.go.click(); threading.Thread(target=player, daemon=True).start(); QtCore.QTimer.singleShot(20000, lambda: w.grab().save(out + "_live.png"))
        def player():
            try:
                import soundcard as sc; x = np.frombuffer(wave.open(wav).readframes(10**9), np.int16).astype(np.float32) / 32768; time.sleep(2); sc.default_speaker().play(x, samplerate=16000); time.sleep(1)
            except Exception as e: errs.append("player " + repr(e))
            QtCore.QMetaObject.invokeMethod(w.go, "click", QtCore.Qt.QueuedConnection)
        def fin():
            w.grab().save(out + "_end.png"); json.dump(dict(text=w.ed.toPlainText(), errs=errs, status=w.st.text(), file=str(w.file), devices=[w.src.itemText(k) for k in range(w.src.count())], stats=w.live.stats if w.live else None), open(out + ".json", "w", encoding="utf-8"), ensure_ascii=False); a.quit()
        w.sig.loaded.connect(go); w.sig.finished.connect(fin)
    sys.exit(a.exec())


if __name__ == "__main__": main()
