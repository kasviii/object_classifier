"""

Demonstrates: CNN-based classification (MobileNet), Feature extraction (ORB),
              Feature matching, Nearest-neighbour recognition framework

Run: python object_classifier.py

Requirements:
    pip install opencv-python numpy Pillow requests

Model files are auto-downloaded on first run.
Registry is saved to 'registry.json' in the same folder.

Registration tips:
  - Draw a tight box around JUST the object/face — exclude background
  - Use good lighting, avoid plain white backgrounds behind subject
  - Register from a few different angles for better matching
"""

import tkinter as tk
from tkinter import filedialog, messagebox, simpledialog
import cv2
import numpy as np
from PIL import Image, ImageTk
import json, os, threading, time, urllib.request

# ── palette ───────────────────────────────────────────────────────────────────
BG      = "#0d0d14"
CARD    = "#14141f"
ACCENT  = "#7c6ff7"
ACCENT2 = "#4ecdc4"
TXT     = "#e8e8f0"
TXT_DIM = "#6b6b80"
BORDER  = "#252535"
GREEN   = "#56cf8a"
ORANGE  = "#f5a623"
RED     = "#f25f5c"

WIN_W, WIN_H   = 1300, 860
FEED_W, FEED_H = 720, 480
REGISTRY_FILE  = "registry.json"

# ── MobileNet ─────────────────────────────────────────────────────────────────
MODEL_DIR  = os.path.dirname(os.path.abspath(__file__))
PROTO_URL  = "https://raw.githubusercontent.com/chuanqi305/MobileNet-SSD/master/MobileNetSSD_deploy.prototxt"
MODEL_URL  = "https://github.com/chuanqi305/MobileNet-SSD/raw/master/MobileNetSSD_deploy.caffemodel"
PROTO_PATH = os.path.join(MODEL_DIR, "MobileNetSSD_deploy.prototxt")
MODEL_PATH = os.path.join(MODEL_DIR, "MobileNetSSD_deploy.caffemodel")

CLASSES = [
    "background","aeroplane","bicycle","bird","boat","bottle","bus","car",
    "cat","chair","cow","diningtable","dog","horse","motorbike","person",
    "pottedplant","sheep","sofa","train","tvmonitor"
]
CLASS_COLOURS = {
    "person":(124,111,247),"dog":(78,205,196),"cat":(86,207,138),
    "car":(245,166,35),"bird":(242,95,92),"bottle":(255,107,157),
    "chair":(150,200,255),"sofa":(200,160,120),
    "tvmonitor":(180,100,220),"bus":(255,200,80),
}
def get_col(label):
    for k,v in CLASS_COLOURS.items():
        if k in label.lower(): return v
    return (180,180,200)


# ── model download ────────────────────────────────────────────────────────────
def ensure_models(cb):
    for url, path, name in [
        (PROTO_URL, PROTO_PATH, "prototxt"),
        (MODEL_URL, MODEL_PATH, "caffemodel (~23 MB)"),
    ]:
        if not os.path.exists(path):
            cb(f"Downloading {name}…")
            try: urllib.request.urlretrieve(url, path)
            except Exception as e:
                cb(f"Download failed: {e}"); return False
    return True


# ── ORB helpers ───────────────────────────────────────────────────────────────
def extract_orb(img, n=600):
    orb  = cv2.ORB_create(nfeatures=n)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, des = orb.detectAndCompute(gray, None)
    return des

def match_score(d1, d2):
    if d1 is None or d2 is None or len(d1) < 5 or len(d2) < 5:
        return 0.0
    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    ms = bf.match(d1, d2)
    if not ms: return 0.0
    good = [m for m in ms if m.distance < 55]
    return len(good) / max(len(ms), 1)


# ── registry persistence ──────────────────────────────────────────────────────
def load_registry():
    if not os.path.exists(REGISTRY_FILE): return {}
    try:
        with open(REGISTRY_FILE) as f: raw = json.load(f)
        out = {}
        for name, d in raw.items():
            out[name] = {
                "descriptors":   np.array(d["descriptors"], dtype=np.uint8),
                "registered_at": d.get("registered_at",""),
                "thumbnail":     d.get("thumbnail"),
            }
        return out
    except Exception: return {}

def save_registry(reg):
    raw = {}
    for name, d in reg.items():
        raw[name] = {
            "descriptors":   d["descriptors"].tolist(),
            "registered_at": d.get("registered_at",""),
            "thumbnail":     d.get("thumbnail"),
        }
    with open(REGISTRY_FILE,"w") as f: json.dump(raw, f)


# ── registration dialog ───────────────────────────────────────────────────────
class RegisterDialog(tk.Toplevel):
    """
    Shows the current frame. User draws a rectangle around the subject,
    then types a name and confirms.
    """
    MAX_W, MAX_H = 700, 500

    def __init__(self, parent, frame_bgr):
        super().__init__(parent)
        self.title("Register Object — draw a box around it")
        self.configure(bg=BG)
        self.resizable(False, False)
        self.grab_set()

        self.orig    = frame_bgr.copy()
        self.result  = None          # (name, cropped_bgr) on success

        # fit image
        h, w  = self.orig.shape[:2]
        scale = min(self.MAX_W/w, self.MAX_H/h, 1.0)
        self.scale = scale
        self.disp  = cv2.resize(self.orig, (int(w*scale), int(h*scale)),
                                interpolation=cv2.INTER_AREA)
        dh, dw = self.disp.shape[:2]

        # drawing state
        self._sx = self._sy = self._ex = self._ey = 0
        self._drawing = False
        self._rect_done = False

        # ── instructions ──────────────────────────────────────────────────
        tk.Label(self, text="① Draw a tight box around JUST the object (face, mug, etc.)",
                 bg=BG, fg=ACCENT2, font=("Helvetica", 10, "bold")).pack(pady=(12,2))
        tk.Label(self,
                 text="Exclude as much background as possible — white walls cause false matches.",
                 bg=BG, fg=TXT_DIM, font=("Helvetica", 9)).pack()

        # ── canvas ────────────────────────────────────────────────────────
        self.cv = tk.Canvas(self, width=dw, height=dh,
                            bg="#111120", highlightthickness=0, cursor="crosshair")
        self.cv.pack(padx=12, pady=8)
        self.cv.bind("<ButtonPress-1>",   self._press)
        self.cv.bind("<B1-Motion>",       self._drag)
        self.cv.bind("<ButtonRelease-1>", self._release)

        self._base_ph = self._to_ph(self.disp)
        self.cv.create_image(0, 0, anchor="nw", image=self._base_ph)

        # ── name entry ────────────────────────────────────────────────────
        row = tk.Frame(self, bg=BG)
        row.pack(fill="x", padx=12, pady=4)
        tk.Label(row, text="② Name:", bg=BG, fg=TXT,
                 font=("Helvetica", 10, "bold")).pack(side="left", padx=(0,8))
        self._name_var = tk.StringVar()
        tk.Entry(row, textvariable=self._name_var,
                 font=("Helvetica", 11), width=24,
                 bg="#1e1e30", fg=TXT,
                 insertbackground=TXT).pack(side="left")
        tk.Label(row, text='e.g. "Poppy", "My Mug"',
                 bg=BG, fg=TXT_DIM, font=("Helvetica", 9)).pack(side="left", padx=8)

        # tips
        tk.Label(self,
                 text="Tips: good lighting · face close-up · avoid plain white backgrounds",
                 bg=BG, fg=ORANGE, font=("Helvetica", 9, "italic")).pack(pady=(0,4))

        # ── buttons ───────────────────────────────────────────────────────
        btn_row = tk.Frame(self, bg=BG)
        btn_row.pack(pady=(4,12))
        tk.Button(btn_row, text="Cancel", command=self.destroy,
                  bg="#333344", fg=TXT, relief="flat", bd=0,
                  font=("Helvetica", 10), padx=16, pady=6,
                  cursor="hand2").pack(side="left", padx=8)
        tk.Button(btn_row, text="Register ✓", command=self._confirm,
                  bg=GREEN, fg="#0d0d14", relief="flat", bd=0,
                  font=("Helvetica", 10, "bold"), padx=16, pady=6,
                  cursor="hand2").pack(side="left", padx=8)

    @staticmethod
    def _to_ph(bgr):
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        return ImageTk.PhotoImage(Image.fromarray(rgb))

    def _press(self, e):
        self._sx, self._sy = e.x, e.y
        self._drawing = True
        self._rect_done = False

    def _drag(self, e):
        if not self._drawing: return
        self._ex, self._ey = e.x, e.y
        self._redraw()

    def _release(self, e):
        self._ex, self._ey = e.x, e.y
        self._drawing = False
        self._rect_done = True
        self._redraw()

    def _redraw(self):
        self.cv.delete("all")
        self.cv.create_image(0, 0, anchor="nw", image=self._base_ph)
        if self._rect_done or self._drawing:
            self.cv.create_rectangle(
                self._sx, self._sy, self._ex, self._ey,
                outline=GREEN, width=2, dash=(6,3))
            # dim outside
            # show crop size hint
            w = abs(self._ex - self._sx)
            h = abs(self._ey - self._sy)
            self.cv.create_text(
                self._sx + w//2, min(self._sy, self._ey) - 6,
                text=f"{int(w/self.scale)}×{int(h/self.scale)}px",
                fill=GREEN, font=("Courier", 9))

    def _confirm(self):
        name = self._name_var.get().strip()
        if not name:
            messagebox.showwarning("No name", "Please enter a name.", parent=self)
            return

        if not self._rect_done or abs(self._ex-self._sx) < 10 or \
                abs(self._ey-self._sy) < 10:
            messagebox.showwarning("No box drawn",
                "Please draw a rectangle around the object first.", parent=self)
            return

        # crop from original full-res image
        s  = self.scale
        x1 = int(min(self._sx, self._ex) / s)
        y1 = int(min(self._sy, self._ey) / s)
        x2 = int(max(self._sx, self._ex) / s)
        y2 = int(max(self._sy, self._ey) / s)
        h, w = self.orig.shape[:2]
        x1,y1 = max(0,x1), max(0,y1)
        x2,y2 = min(w,x2), min(h,y2)

        crop = self.orig[y1:y2, x1:x2]
        if crop.size == 0:
            messagebox.showwarning("Bad crop", "Crop area is empty.", parent=self)
            return

        self.result = (name, crop)
        self.destroy()


# ── main app ──────────────────────────────────────────────────────────────────
class ObjectClassifier(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Object Classifier")
        self.geometry(f"{WIN_W}x{WIN_H}")
        self.configure(bg=BG)
        self.resizable(True, True)

        self.net           = None
        self.registry      = load_registry()
        self.cap           = None
        self.running       = False
        self.current_frame = None
        self._refs         = []
        self._status       = tk.StringVar(value="Initialising…")
        self._conf_thresh  = tk.DoubleVar(value=0.45)
        self._match_thresh = tk.DoubleVar(value=0.12)

        self._build_ui()
        threading.Thread(target=self._init_model, daemon=True).start()

    # ── UI ────────────────────────────────────────────────────────────────────
    def _build_ui(self):
        bar = tk.Frame(self, bg="#0a0a12", height=56)
        bar.pack(fill="x")
        bar.pack_propagate(False)

        tk.Label(bar, text="Object Classifier + Registry",
                 font=("Georgia",17,"bold"),
                 bg="#0a0a12", fg=TXT).pack(side="left", padx=20, pady=10)
        tk.Label(bar, text="CNN Detection + ORB Feature Matching",
                 font=("Courier",10), bg="#0a0a12", fg=ACCENT).pack(side="left", padx=4)

        tk.Button(bar, text="Register Object", command=self._open_register,
                  bg=GREEN, fg="#0d0d14", font=("Helvetica",10,"bold"),
                  relief="flat", bd=0, padx=14, pady=6,
                  cursor="hand2").pack(side="right", padx=8, pady=10)
        tk.Button(bar, text="Upload Image", command=self._load_image,
                  bg="#333344", fg=TXT, font=("Helvetica",10,"bold"),
                  relief="flat", bd=0, padx=14, pady=6,
                  cursor="hand2").pack(side="right", padx=4, pady=10)
        self._webcam_btn = tk.Button(
                  bar, text="Start Webcam", command=self._toggle_webcam,
                  bg=ACCENT, fg="white", font=("Helvetica",10,"bold"),
                  relief="flat", bd=0, padx=14, pady=6, cursor="hand2")
        self._webcam_btn.pack(side="right", padx=4, pady=10)

        sb = tk.Frame(self, bg="#0a0a12", height=26)
        sb.pack(fill="x", side="bottom")
        sb.pack_propagate(False)
        tk.Label(sb, textvariable=self._status,
                 bg="#0a0a12", fg=TXT_DIM,
                 font=("Courier",9)).pack(side="left", padx=16, pady=4)

        body = tk.Frame(self, bg=BG)
        body.pack(fill="both", expand=True)

        left = tk.Frame(body, bg=BG)
        left.pack(side="left", fill="both", expand=True, padx=8, pady=8)

        feed_card = tk.Frame(left, bg=CARD,
                             highlightbackground=BORDER, highlightthickness=1)
        feed_card.pack(fill="both", expand=True)

        tk.Label(feed_card, text="Live Feed — detections drawn in real time",
                 bg=CARD, fg=ACCENT2,
                 font=("Courier",10,"bold")).pack(anchor="w", padx=10, pady=(8,2))

        self.feed_lbl = tk.Label(feed_card, bg="#0a0a10")
        self.feed_lbl.pack(padx=6, pady=4)

        self._det_lbl = tk.Label(feed_card, text="No detections yet",
                                 bg=CARD, fg=ORANGE, font=("Courier",9),
                                 wraplength=680, justify="left")
        self._det_lbl.pack(anchor="w", padx=10)

        tk.Label(feed_card,
                 text="MobileNet-SSD detects objects (purple/teal boxes). "
                      "ORB matching identifies your registered objects (green banner). "
                      "Draw a tight crop box when registering to avoid background confusion.",
                 bg=CARD, fg=TXT_DIM, font=("Helvetica",9),
                 wraplength=700, justify="left").pack(anchor="w", padx=10, pady=(4,8))

        sl = tk.Frame(left, bg=CARD,
                      highlightbackground=BORDER, highlightthickness=1)
        sl.pack(fill="x", pady=(6,0))
        self._add_slider(sl, "Detection Confidence", self._conf_thresh,
                         0.1, 0.95, 0.05, "Min confidence to show a detection")
        self._add_slider(sl, "Registry Match Threshold", self._match_thresh,
                         0.05, 0.5, 0.01,
                         "Min ORB score to recognise a registered object — raise if too many false matches")

        self._build_sidebar(body)
        self._show_placeholder()

    def _add_slider(self, parent, label, var, mn, mx, res, hint):
        grp = tk.Frame(parent, bg=CARD)
        grp.pack(side="left", fill="x", expand=True, padx=16, pady=8)
        hdr = tk.Frame(grp, bg=CARD)
        hdr.pack(fill="x")
        tk.Label(hdr, text=label, bg=CARD, fg=TXT,
                 font=("Helvetica",10,"bold")).pack(side="left")
        vl = tk.Label(hdr, text=f"{var.get():.2f}", bg=CARD, fg=ACCENT,
                      font=("Courier",10,"bold"))
        vl.pack(side="right")
        tk.Label(grp, text=hint, bg=CARD, fg=TXT_DIM,
                 font=("Helvetica",8)).pack(anchor="w")
        tk.Scale(grp, from_=mn, to=mx, resolution=res, variable=var,
                 orient="horizontal", bg=CARD, fg=TXT, troughcolor=BORDER,
                 activebackground=ACCENT, highlightthickness=0,
                 showvalue=False, relief="flat",
                 command=lambda v, vl=vl, vr=var:
                     vl.config(text=f"{vr.get():.2f}")).pack(fill="x")

    def _build_sidebar(self, parent):
        side = tk.Frame(parent, bg=CARD, width=270,
                        highlightbackground=BORDER, highlightthickness=1)
        side.pack(side="right", fill="y")
        side.pack_propagate(False)

        tk.Label(side, text="My Registry", bg=CARD, fg=TXT,
                 font=("Georgia",13,"bold")).pack(pady=(18,2), padx=16, anchor="w")
        tk.Label(side,
                 text="Draw a tight box when registering.\nExclude white/plain backgrounds.",
                 bg=CARD, fg=ORANGE, font=("Helvetica",9,"italic"),
                 justify="left").pack(padx=16, anchor="w")
        tk.Frame(side, bg=BORDER, height=1).pack(fill="x", padx=16, pady=8)

        lf = tk.Frame(side, bg=CARD)
        lf.pack(fill="both", expand=True, padx=8)
        self._reg_canvas = tk.Canvas(lf, bg=CARD, highlightthickness=0)
        vsb = tk.Scrollbar(lf, orient="vertical", command=self._reg_canvas.yview)
        self._reg_canvas.configure(yscrollcommand=vsb.set)
        vsb.pack(side="right", fill="y")
        self._reg_canvas.pack(fill="both", expand=True)
        self._reg_inner = tk.Frame(self._reg_canvas, bg=CARD)
        self._reg_canvas.create_window((0,0), window=self._reg_inner, anchor="nw")
        self._reg_inner.bind("<Configure>", lambda e:
            self._reg_canvas.configure(
                scrollregion=self._reg_canvas.bbox("all")))

        self._refresh_registry_list()

        tk.Frame(side, bg=BORDER, height=1).pack(fill="x", padx=16, pady=8)
        tk.Label(side, text="How it works", bg=CARD, fg=TXT,
                 font=("Georgia",11,"bold")).pack(padx=16, anchor="w")
        for col, txt in [
            (ACCENT,  "MobileNet-SSD (CNN)\ndetects object regions"),
            (ACCENT2, "ORB extracts binary\nfeature descriptors"),
            (GREEN,   "BF Matcher compares\ndescriptors to registry"),
            (ORANGE,  "Crop = only the object\nno background noise"),
            (RED,     "Best match above threshold\n→ shows registered name"),
        ]:
            r = tk.Frame(side, bg=CARD)
            r.pack(fill="x", padx=16, pady=2)
            tk.Label(r, text="▶", bg=CARD, fg=col,
                     font=("Helvetica",9)).pack(side="left", padx=(0,6), anchor="n")
            tk.Label(r, text=txt, bg=CARD, fg=TXT_DIM,
                     font=("Helvetica",9), justify="left").pack(side="left", anchor="w")

    def _refresh_registry_list(self):
        for w in self._reg_inner.winfo_children(): w.destroy()

        if not self.registry:
            tk.Label(self._reg_inner,
                     text="No objects registered yet.\nClick 'Register Object' to add.",
                     bg=CARD, fg=TXT_DIM, font=("Helvetica",9),
                     justify="left").pack(padx=8, pady=8, anchor="w")
            return

        for name, data in self.registry.items():
            row = tk.Frame(self._reg_inner, bg="#1a1a2e",
                           highlightbackground=BORDER, highlightthickness=1)
            row.pack(fill="x", padx=4, pady=3)

            if data.get("thumbnail"):
                try:
                    arr = np.array(data["thumbnail"], dtype=np.uint8).reshape(48,48,3)
                    ph  = ImageTk.PhotoImage(
                              Image.fromarray(cv2.cvtColor(arr, cv2.COLOR_BGR2RGB)))
                    lbl = tk.Label(row, image=ph, bg="#1a1a2e")
                    lbl.image = ph
                    lbl.pack(side="left", padx=6, pady=4)
                    self._refs.append(ph)
                except Exception: pass

            info = tk.Frame(row, bg="#1a1a2e")
            info.pack(side="left", fill="x", expand=True, padx=4, pady=4)
            tk.Label(info, text=name, bg="#1a1a2e", fg=GREEN,
                     font=("Helvetica",10,"bold")).pack(anchor="w")
            tk.Label(info,
                     text=f"{data.get('registered_at','')}\n"
                          f"{len(data['descriptors'])} descriptors",
                     bg="#1a1a2e", fg=TXT_DIM,
                     font=("Helvetica",8)).pack(anchor="w")

            tk.Button(row, text="✕", command=lambda n=name: self._delete(n),
                      bg="#1a1a2e", fg=RED, relief="flat", bd=0,
                      font=("Helvetica",10), cursor="hand2").pack(side="right", padx=8)

    # ── model ─────────────────────────────────────────────────────────────────
    def _init_model(self):
        self._set_status("Checking model files…")
        if not ensure_models(self._set_status): return
        try:
            self.net = cv2.dnn.readNetFromCaffe(PROTO_PATH, MODEL_PATH)
            self._set_status("Model ready. Start webcam or upload an image.")
        except Exception as e:
            self._set_status(f"Model load error: {e}")

    def _set_status(self, msg):
        self.after(0, lambda: self._status.set(msg))

    # ── placeholder ───────────────────────────────────────────────────────────
    def _show_placeholder(self):
        ph = np.full((FEED_H, FEED_W, 3), 18, dtype=np.uint8)
        cv2.putText(ph, "Start Webcam  or  Upload Image",
                    (130, FEED_H//2-16), cv2.FONT_HERSHEY_SIMPLEX,
                    0.8, (100,100,130), 1, cv2.LINE_AA)
        cv2.putText(ph, "Then 'Register Object' -> draw a box -> name it",
                    (100, FEED_H//2+20), cv2.FONT_HERSHEY_SIMPLEX,
                    0.58, (80,80,110), 1, cv2.LINE_AA)
        self._display(ph)

    # ── webcam ────────────────────────────────────────────────────────────────
    def _toggle_webcam(self):
        if self.running: self._stop_webcam()
        else:            self._start_webcam()

    def _start_webcam(self):
        self.cap = cv2.VideoCapture(0)
        if not self.cap.isOpened():
            messagebox.showerror("Error", "Cannot open webcam."); return
        self.running = True
        self._webcam_btn.config(text="Stop Webcam", bg=RED)
        self._set_status("Webcam running. Click 'Register Object' to name what you see.")
        threading.Thread(target=self._webcam_loop, daemon=True).start()

    def _stop_webcam(self):
        self.running = False
        if self.cap: self.cap.release(); self.cap = None
        self._webcam_btn.config(text="Start Webcam", bg=ACCENT)
        self._set_status("Webcam stopped.")

    def _webcam_loop(self):
        while self.running:
            ret, frame = self.cap.read()
            if not ret: break
            self.current_frame = frame.copy()
            vis = self._process(frame)
            self.after(0, lambda f=vis: self._display(f))
            time.sleep(0.03)

    # ── image upload ──────────────────────────────────────────────────────────
    def _load_image(self):
        self._stop_webcam()
        path = filedialog.askopenfilename(
            filetypes=[("Images","*.jpg *.jpeg *.png *.bmp *.tiff *.webp"),
                       ("All","*.*")])
        if not path: return
        img = cv2.imread(path)
        if img is None: messagebox.showerror("Error","Cannot open file."); return
        h,w = img.shape[:2]
        if max(h,w) > 1200:
            s = 1200/max(h,w); img = cv2.resize(img,(int(w*s),int(h*s)))
        self.current_frame = img.copy()
        self._display(self._process(img))
        self._set_status(f"Image: {os.path.basename(path)}")

    # ── detection + matching ──────────────────────────────────────────────────
    def _process(self, frame):
        vis  = frame.copy()
        dets = []

        if self.net is not None:
            h,w   = frame.shape[:2]
            blob  = cv2.dnn.blobFromImage(cv2.resize(frame,(300,300)),
                                          0.007843,(300,300),127.5)
            self.net.setInput(blob)
            out   = self.net.forward()
            ct    = self._conf_thresh.get()
            for i in range(out.shape[2]):
                conf = float(out[0,0,i,2])
                if conf < ct: continue
                idx  = int(out[0,0,i,1])
                if idx >= len(CLASSES): continue
                lbl  = CLASSES[idx]
                if lbl == "background": continue
                x1 = max(0,int(out[0,0,i,3]*w)); y1 = max(0,int(out[0,0,i,4]*h))
                x2 = min(w,int(out[0,0,i,5]*w)); y2 = min(h,int(out[0,0,i,6]*h))
                dets.append((lbl,conf,x1,y1,x2,y2))

        # ORB registry match
        best_name, best_score = None, self._match_thresh.get()
        if self.registry:
            fdes = extract_orb(frame)
            for name, data in self.registry.items():
                sc = match_score(fdes, data["descriptors"])
                if sc > best_score:
                    best_score, best_name = sc, name

        # draw detections
        for lbl,conf,x1,y1,x2,y2 in dets:
            col = get_col(lbl)
            cv2.rectangle(vis,(x1,y1),(x2,y2),col,2)
            txt = f"{lbl} {conf:.0%}"
            (tw,th),_ = cv2.getTextSize(txt,cv2.FONT_HERSHEY_SIMPLEX,0.55,1)
            cv2.rectangle(vis,(x1,y1-th-8),(x1+tw+6,y1),col,-1)
            cv2.putText(vis,txt,(x1+3,y1-4),
                        cv2.FONT_HERSHEY_SIMPLEX,0.55,(255,255,255),1,cv2.LINE_AA)

        # registry banner
        if best_name:
            h,w = vis.shape[:2]
            cv2.rectangle(vis,(0,0),(w,44),(20,80,40),-1)
            cv2.putText(vis, f"  Registry: {best_name}  (score {best_score:.2f})",
                        (8,30), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                        (86,207,138), 2, cv2.LINE_AA)

        det_txt = ("  |  ".join(f"{l} {c:.0%}" for l,c,*_ in
                   sorted(dets,key=lambda x:-x[1])[:4])
                   or "No detections")
        if best_name:
            det_txt += f"   ●  Registry: {best_name} ({best_score:.2f})"
        self.after(0, lambda t=det_txt: self._det_lbl.config(text=t))
        return vis

    def _display(self, bgr):
        h,w   = bgr.shape[:2]
        scale = min(FEED_W/w, FEED_H/h, 1.0)
        nw,nh = int(w*scale), int(h*scale)
        small = cv2.resize(bgr,(nw,nh), interpolation=cv2.INTER_AREA)
        rgb   = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
        ph    = ImageTk.PhotoImage(Image.fromarray(rgb))
        self.feed_lbl.config(image=ph, width=nw, height=nh)
        self.feed_lbl.image = ph

    # ── register ──────────────────────────────────────────────────────────────
    def _open_register(self):
        if self.current_frame is None:
            messagebox.showwarning("No frame",
                "Start the webcam or load an image first."); return

        dlg = RegisterDialog(self, self.current_frame)
        self.wait_window(dlg)

        if dlg.result is None: return
        name, crop = dlg.result

        des = extract_orb(crop)
        if des is None or len(des) < 10:
            messagebox.showwarning("Too few features",
                "Not enough texture in the selected region.\n\n"
                "Tips:\n"
                "• Choose a textured area (face, pattern, logo)\n"
                "• Avoid plain white / blank regions\n"
                "• Get closer to the subject\n"
                "• Improve lighting")
            return

        from datetime import datetime
        thumb = cv2.resize(crop,(48,48)).tolist()
        self.registry[name] = {
            "descriptors":   des,
            "registered_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
            "thumbnail":     thumb,
        }
        save_registry(self.registry)
        self._refresh_registry_list()
        self._set_status(
            f"'{name}' registered with {len(des)} ORB descriptors from cropped region. "
            "It will now be recognised in future frames.")

    def _delete(self, name):
        if messagebox.askyesno("Delete", f"Remove '{name}' from registry?"):
            del self.registry[name]
            save_registry(self.registry)
            self._refresh_registry_list()
            self._set_status(f"'{name}' removed.")

    def on_close(self):
        self._stop_webcam()
        self.destroy()


if __name__ == "__main__":
    try:
        import cv2, numpy
        from PIL import Image
    except ImportError as e:
        print(f"\nMissing library: {e}")
        print("Install:  pip install opencv-python numpy Pillow\n")
        exit(1)

    app = ObjectClassifier()
    app.protocol("WM_DELETE_WINDOW", app.on_close)
    app.mainloop()
