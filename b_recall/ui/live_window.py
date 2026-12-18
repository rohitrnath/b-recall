"""Optional desktop UI. Only the Tk thread touches widgets or PhotoImages."""
from __future__ import annotations

import queue
import threading
import time

import cv2

BG = "#0d1624"
PANEL = "#172537"
TEXT = "#f3f7fc"
MUTED = "#b0c1d5"
MINT = "#60e2c2"
AMBER = "#ffcb80"


def fit(image, width, height):
    """Preserve the whole field of view, including text close to the edges."""
    h, w = image.shape[:2]
    scale = min(width / w, height / h)
    return cv2.resize(image, (max(1, round(w * scale)), max(1, round(h * scale))),
                      interpolation=cv2.INTER_LINEAR)


class LiveWindow:
    def __init__(self, camera, stopped, profile, voice=False, wake="hey recall", no_tts=False):
        try:
            import tkinter as tk
            from tkinter import font
            from PIL import Image, ImageTk
        except ImportError as exc:
            raise RuntimeError("GUI needs Tk and Pillow. Install python3-tk and requirements-live.txt.") from exc
        try:
            self.root = root = tk.Tk()
        except tk.TclError as exc:
            raise RuntimeError("Cannot open the desktop display. Check DISPLAY or use --headless.") from exc
        self.camera, self.stopped = camera, stopped
        self.commands, self.events = queue.Queue(), queue.Queue()
        self.end_recording = threading.Event()
        self.voice, self.wake = voice, wake
        self.audio, self.mic = not no_tts, True
        self.ready = self.recording = False
        self.deadline = 0
        self.data = {"state": "Starting", "transcript": "", "response": ""}
        self.last_frame = self.inset = self.preview = None
        self._photo = lambda bgr: ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)), master=root)
        self.fps_time, self.count = time.monotonic(), 0
        self.fps = 0
        root.title("B Recall   •   Local visual memory")
        root.configure(bg=BG)
        root.geometry(f"{min(1100, root.winfo_screenwidth()-40)}x{min(780, root.winfo_screenheight()-80)}")
        root.minsize(680, 510)
        root.protocol("WM_DELETE_WINDOW", self.close)
        root.bind("<Escape>", self.close)
        root.bind("<F4>", self.talk)
        family = font.nametofont("TkDefaultFont").actual("family")
        small = (family, -13, "bold")
        regular = (family, -16)
        large = (family, -20, "bold")
        top = tk.Frame(root, bg=BG)
        top.pack(fill="x", padx=20, pady=14)

        def label(parent, text="", fg=MUTED, style=small):
            return tk.Label(parent, text=text, font=style, fg=fg, bg=BG, anchor="w")

        label(top, "B", MINT, large).pack(side="left")
        label(top, "Recall", TEXT, large).pack(side="left", padx=(2, 18))
        label(top, profile.capitalize() + "   /   Local").pack(side="left")
        self.status = label(top, "Starting", MINT)
        self.status.pack(side="right")
        self.sound = label(top, "Audio on" if self.audio else "Audio off")
        self.sound.pack(side="right", padx=22)

        controls = tk.Frame(root, bg=BG)
        controls.pack(side="bottom", fill="x", padx=18, pady=(0, 16))
        self.details = label(root)
        self.details.pack(side="bottom", fill="x", padx=18, pady=10)
        self.entry = tk.Entry(controls, font=regular, bg=PANEL, fg=TEXT, insertbackground=TEXT,
                              disabledbackground=PANEL, disabledforeground=MUTED, relief="flat", bd=0)
        self.entry.pack(side="left", fill="both", expand=True, ipady=10, ipadx=8)
        self.entry.bind("<Return>", self.submit)

        def button(text, action, width):
            b = tk.Button(controls, text=text, command=action, font=small, relief="flat", bd=0, width=width,
                          activebackground=TEXT, activeforeground=BG, disabledforeground="#8294ab", cursor="hand2")
            b.pack(side="left", fill="y", padx=(8, 0))
            return b

        self.ask = button("Ask", self.submit, 7)
        self.record = button("Talk   F4", self.talk, 12)
        self.canvas = c = tk.Canvas(root, bg="#050b11", borderwidth=0, highlightthickness=0)
        c.pack(fill="both", expand=True)
        self.feed = c.create_image(0, 0)
        self.lost = c.create_text(0, 0, fill=MUTED, font=regular)
        self.badge = tk.Label(c, font=small, fg=TEXT, bg=BG, padx=12, pady=7)
        self.badge.place(x=16, y=16)
        self.evidence = tk.Label(c, font=small, fg=MINT, bg=BG, compound="top", padx=4, pady=4)
        # A native text overlay wraps paragraphs and supports scrolling even on compact displays.
        self.caption = tk.Text(c, wrap="word", bg=BG, fg=TEXT, borderwidth=0, highlightthickness=0,
                               padx=16, pady=10, cursor="arrow", font=regular, spacing1=2, spacing3=2)
        self.caption.tag_configure("who", font=small, foreground=MINT)
        self.caption.tag_configure("reply", font=large, foreground=TEXT)
        self.caption.tag_configure("hint", foreground=MUTED)
        c.bind("<Configure>", lambda _: self._captions())
        self._controls()

    def post(self, **fields):
        """Thread-safe. Carries captions and immutable analysis snapshots, never a frame backlog."""
        self.events.put(fields)

    def _controls(self):
        edit = self.ready and not self.recording and not self.voice
        self.entry.configure(state="normal" if edit else "disabled")
        self.ask.configure(state="normal" if edit else "disabled", bg=MINT if edit else PANEL, fg=BG)
        talk = (edit or self.recording) and self.mic
        self.record.configure(state="normal" if talk else "disabled",
                              text="Stop   F4" if self.recording else "Wake word" if self.voice else
                              "Talk   F4" if self.mic else "Mic offline",
                              bg=AMBER if self.recording else PANEL, fg=BG if self.recording else TEXT)
        if edit:
            self.entry.focus_set()

    def submit(self, event=None):
        text = self.entry.get().strip()
        if self.ready and not self.voice and text:
            self.entry.delete(0, "end")
            self.ready = False
            self._controls()
            self.commands.put(text)

    def talk(self, event=None):
        if self.recording:
            self.end_recording.set()
            self.recording = False
            self._controls()
        elif self.ready and self.mic and not self.voice:
            self.ready = False
            self.end_recording.clear()
            self._controls()
            self.commands.put(None)

    def _captions(self):
        box, data = self.caption, self.data
        box.configure(state="normal")
        box.delete("1.0", "end")
        if data["transcript"] or data["response"]:
            box.insert("end", "YOU     ", "who")
            box.insert("end", data["transcript"] + "\n")
            box.insert("end", "B RECALL     ", "who")
            box.insert("end", data["response"] or data["state"] + "…", "reply")
        else:
            box.insert("end", "TRY ASKING     ", "who")
            box.insert("end", "What can you see?", "reply")
            hint = f'Say “{self.wake}” before every command.' if self.voice else (
                "Type below and press Enter. Press F4 to start and stop talking." if self.mic else
                "Type a question below and press Enter.")
            box.insert("end", "\n" + hint, "hint")
        box.configure(state="disabled")
        box.place(relx=0.5, rely=1, anchor="s", y=-14, relwidth=1, width=-32, height=84)
        # Tk computes wrapping after the geometry change. Grow only for longer answers.
        self.root.after_idle(self._wrap)

    def _wrap(self):
        box = self.caption
        lines = box.count("1.0", "end", "displaylines")
        if lines:
            height = min(max(84, 24 + lines[0] * 28), max(84, self.canvas.winfo_height() // 2))
            box.place_configure(height=height)
            box.yview_moveto(0)
            if height < 24 + lines[0] * 28:
                self.details.configure(text="Scroll over the captions for the full answer")

    def _update(self):
        changed = False
        while True:
            try:
                fields = self.events.get_nowait()
            except queue.Empty:
                break
            changed = True
            if "snapshot" in fields:
                photo = fields.pop("snapshot")
                self.evidence.place_forget()
                self.inset = None
                if photo is not None:
                    self.inset = self._photo(fit(photo, 210, 128))
                    self.evidence.configure(image=self.inset, text=fields["source"])
                    self.evidence.place(relx=1, x=-16, y=16, anchor="ne")
            if "confirm_s" in fields:
                seconds = fields.pop("confirm_s")
                self.deadline = time.monotonic() + seconds if seconds else 0
            if fields.get("mic_failed"):
                self.voice = self.mic = False
            if fields.get("audio_failed"):
                self.sound.configure(text="Audio unavailable", fg=AMBER)
            self.data.update(fields)
        if changed:
            d = self.data
            self.ready, self.recording = d.get("ready", False), d.get("recording", False)
            self.status.configure(text=d["state"])
            self.details.configure(text=d.get("detail", "Local processing"))
            self._controls()
            self._captions()

    def _tick(self):
        started = time.monotonic()
        if self.stopped.is_set():
            self.root.quit()
            return
        self._update()
        c = self.canvas
        w, h = c.winfo_width(), c.winfo_height()
        seq, frame = self.camera.latest()
        key = (seq if frame else None, w, h)
        if key != self.last_frame:
            c.coords(self.feed, w // 2, h // 2)
            c.coords(self.lost, w // 2, h // 2)
            c.itemconfigure(self.lost, text="" if frame else f"{self.camera.source} unavailable • retrying…")
            if frame:
                self.count += 1
                if self.camera.still is None or self.preview is None or self.last_frame[1:] != (w, h):
                    self.preview = self._photo(fit(frame.image, w, h))
            else:
                self.preview = None
            c.itemconfigure(self.feed, image=self.preview or "")
            self.last_frame = key
        now = time.monotonic()
        if self.ready and self.deadline:
            remaining = self.deadline - now
            self.status.configure(text=f"Yes or no   •   {int(remaining)+1}s" if remaining > 0 else "Confirmation expired")
        if now - self.fps_time >= 1:
            self.fps = round(self.count / (now - self.fps_time))
            self.fps_time, self.count = now, 0
        rate = "Still image" if self.camera.still is not None else f"{self.fps} fps"
        self.badge.configure(text=f"{self.camera.source}    /    {rate if frame else 'Connecting'}")
        # Include drawing time in the frame budget instead of sleeping a full period after each paint.
        self.root.after(max(1, 33 - round((time.monotonic() - started) * 1000)), self._tick)

    def close(self, event=None):
        self.stopped.set()
        self.root.quit()

    def run(self):
        try:
            self.root.after(0, self._tick)
            self.root.mainloop()
        finally:
            self.stopped.set()
            self.root.destroy()
