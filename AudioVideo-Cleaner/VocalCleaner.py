"""
Requirements:
    noisereduce librosa soundfile scipy numpy moviepy

"""

import tkinter as tk
from tkinter import filedialog, ttk, messagebox
import threading
import os
import numpy as np

try:
    import librosa
    import soundfile as sf
    import noisereduce as nr
    from scipy.signal import butter, sosfilt
    DEPS_OK = True
    MISSING = ""
except ImportError as e:
    DEPS_OK = False
    MISSING = str(e)

try:
    from moviepy.editor import VideoFileClip, AudioFileClip  # type: ignore
    MOVIEPY_OK = True
except ImportError:
    MOVIEPY_OK = False


# ── DSP helpers ──

def bandpass_filter(audio, sr, low_hz=80.0, high_hz=8000.0):
    nyq = sr / 2.0
    sos = butter(N=6, Wn=[low_hz / nyq, high_hz / nyq],
                 btype="band", output="sos")
    return sosfilt(sos, audio).astype(np.float32)


def reduce_noise(audio, sr, strength=0.75):
    noise_clip = audio[: int(sr * 0.5)]
    reduced = nr.reduce_noise(
        y=audio, sr=sr, y_noise=noise_clip,
        prop_decrease=float(np.clip(strength, 0.0, 1.0)),
        stationary=False, n_std_thresh_stationary=1.5,
    )
    return reduced.astype(np.float32)


def normalize(audio, target_db=-3.0):
    peak = np.max(np.abs(audio))
    if peak == 0:
        return audio
    return (audio / peak * 10 ** (target_db / 20.0)).astype(np.float32)


def is_video(path):
    return os.path.splitext(path)[1].lower() in \
        {".mp4", ".mov", ".avi", ".mkv", ".wmv", ".flv", ".webm", ".m4v", ".ts"}


def process_audio(input_path, output_path,
                  noise_strength, apply_bandpass, apply_normalize,
                  keep_video, progress_cb=None):

    def step(msg, pct):
        if progress_cb:
            progress_cb(msg, pct)

    video_source = None
    tmp_audio = None

    try:
        if is_video(input_path):
            if not MOVIEPY_OK:
                raise RuntimeError(
                    "moviepy not installed.\n"
                    "Run: pip install moviepy"
                )
            step("Extracting audio from video…", 8)
            tmp_audio = input_path + "__tmp_audio.wav"
            clip = VideoFileClip(input_path)
            clip.audio.write_audiofile(tmp_audio, logger=None)
            video_source = clip
            load_path = tmp_audio
        else:
            load_path = input_path

        step("Loading audio…", 18)
        audio, sr = librosa.load(load_path, sr=None, mono=True)
        duration = len(audio) / sr
        step(f"Loaded {duration:.1f}s @ {sr} Hz", 25)

        step("Reducing noise…", 35)
        audio = reduce_noise(audio, sr, strength=noise_strength)

        if apply_bandpass:
            step("Applying vocal bandpass filter (80 Hz – 8 kHz)…", 60)
            audio = bandpass_filter(audio, sr)

        if apply_normalize:
            step("Normalizing loudness…", 75)
            audio = normalize(audio)

        # ── output ──
        if is_video(input_path) and keep_video and video_source is not None:
            step("Writing cleaned audio back into video…", 85)
            clean_wav = output_path + "__clean.wav"
            sf.write(clean_wav, audio, sr, subtype="PCM_16")
            clean_audio_clip = AudioFileClip(clean_wav)
            final = video_source.set_audio(clean_audio_clip)
            final.write_videofile(output_path, logger=None,
                                  audio_codec="aac")
            os.remove(clean_wav)
        else:
            step("Saving audio file…", 85)
            sf.write(output_path, audio, sr, subtype="PCM_16")

        step("Done ✓", 100)
        return (f"Saved → {os.path.basename(output_path)}\n"
                f"Duration: {duration:.2f}s  |  Sample rate: {sr} Hz")

    finally:
        if tmp_audio and os.path.exists(tmp_audio):
            os.remove(tmp_audio)
        if video_source:
            video_source.close()


# ── GUI ──

class VocalCleanerApp(tk.Tk):
    BG      = "#0D0D0D"
    SURFACE = "#161616"
    BORDER  = "#2A2A2A"
    ACCENT  = "#00FFB2"
    TEXT    = "#EAEAEA"
    MUTED   = "#6B6B6B"
    WARN    = "#FFB830"

    def __init__(self):
        super().__init__()
        self.title("VocalCleaner")
        self.configure(bg=self.BG)
        self.resizable(False, False)
        self.geometry("580x700")

        self._input_path  = tk.StringVar(value="")
        self._output_path = tk.StringVar(value="")
        self._strength    = tk.DoubleVar(value=0.75)
        self._bandpass    = tk.BooleanVar(value=True)
        self._normalize   = tk.BooleanVar(value=True)
        self._keep_video  = tk.BooleanVar(value=True)
        self._status      = tk.StringVar(value="Select an audio or video file to begin.")
        self._progress    = tk.IntVar(value=0)
        self._file_type   = tk.StringVar(value="")   # "audio" | "video"

        self._build_ui()

        if not DEPS_OK:
            messagebox.showerror(
                "Missing packages",
                f"Install required packages:\n\n"
                f"  pip install noisereduce librosa soundfile scipy numpy\n\n"
                f"Error: {MISSING}"
            )

    # ── layout helpers ──

    def _divider(self):
        tk.Frame(self, bg=self.BORDER, height=1).pack(fill="x", padx=24, pady=8)

    def _section(self, text):
        tk.Label(self, text=text, font=("Courier New", 8, "bold"),
                 fg=self.MUTED, bg=self.BG
                 ).pack(anchor="w", padx=24, pady=(8, 2))

    def _file_row(self, var, cmd):
        row = tk.Frame(self, bg=self.SURFACE,
                       highlightbackground=self.BORDER, highlightthickness=1)
        row.pack(fill="x", padx=24, pady=(0, 4))
        tk.Label(row, textvariable=var,
                 font=("Courier New", 9), fg=self.TEXT, bg=self.SURFACE,
                 anchor="w").pack(side="left", padx=10, pady=7,
                                  fill="x", expand=True)
        tk.Button(row, text="Browse",
                  font=("Courier New", 9, "bold"),
                  fg=self.ACCENT, bg=self.SURFACE,
                  activebackground=self.BORDER, activeforeground=self.ACCENT,
                  relief="flat", bd=0, cursor="hand2",
                  padx=12, pady=7, command=cmd).pack(side="right")

    # ── main build ──

    def _build_ui(self):
        # header
        hdr = tk.Frame(self, bg=self.BG)
        hdr.pack(fill="x", pady=(28, 2))
        tk.Label(hdr, text="VOCAL", font=("Courier New", 28, "bold"),
                 fg=self.ACCENT, bg=self.BG).pack(side="left", padx=24)
        tk.Label(hdr, text="CLEANER", font=("Courier New", 28),
                 fg=self.TEXT, bg=self.BG).pack(side="left")
        tk.Label(self,
                 text="noise reduction  ·  vocal isolation  ·  audio & video",
                 font=("Courier New", 9), fg=self.MUTED, bg=self.BG
                 ).pack(anchor="w", padx=24, pady=(0, 16))

        self._divider()

        self._section("INPUT FILE  (audio or video)")
        self._file_row(self._input_path, self._browse_input)
        self._filetype_badge = tk.Label(
            self, textvariable=self._file_type,
            font=("Courier New", 8, "bold"),
            fg=self.WARN, bg=self.BG)
        self._filetype_badge.pack(anchor="w", padx=28, pady=(0, 4))

        self._section("OUTPUT FILE")
        self._file_row(self._output_path, self._browse_output)

        self._kv_frame = tk.Frame(self, bg=self.BG)
        self._kv_frame.pack(fill="x", padx=24)
        tk.Checkbutton(self._kv_frame, variable=self._keep_video,
                       text="Keep video — replace audio track in original video",
                       font=("Courier New", 9), fg=self.TEXT,
                       bg=self.BG, selectcolor=self.SURFACE,
                       activebackground=self.BG, activeforeground=self.ACCENT
                       ).pack(side="left")
        self._kv_frame.pack_forget()   

        self._divider()

        # strength
        self._section("NOISE REDUCTION STRENGTH")
        srow = tk.Frame(self, bg=self.BG)
        srow.pack(fill="x", padx=24, pady=(4, 2))
        self._slbl = tk.Label(srow, text="75%",
                              font=("Courier New", 12, "bold"),
                              fg=self.ACCENT, bg=self.BG, width=5)
        self._slbl.pack(side="right")
        tk.Scale(srow, variable=self._strength,
                 from_=0.0, to=1.0, resolution=0.05,
                 orient="horizontal", showvalue=False,
                 bg=self.BG, fg=self.TEXT, troughcolor=self.BORDER,
                 highlightthickness=0, activebackground=self.ACCENT,
                 command=lambda v: self._slbl.config(text=f"{float(v):.0%}")
                 ).pack(fill="x", expand=True, side="left")
        hr = tk.Frame(self, bg=self.BG)
        hr.pack(fill="x", padx=24)
        tk.Label(hr, text="gentle", font=("Courier New", 8),
                 fg=self.MUTED, bg=self.BG).pack(side="left")
        tk.Label(hr, text="aggressive", font=("Courier New", 8),
                 fg=self.MUTED, bg=self.BG).pack(side="right")

        # checkboxes
        opts = tk.Frame(self, bg=self.BG)
        opts.pack(fill="x", padx=24, pady=(14, 4))
        for var, lbl, tip in [
            (self._bandpass,  "Vocal bandpass filter",
             "→ removes rumble & hiss, keeps 80 Hz – 8 kHz"),
            (self._normalize, "Peak-normalize output",
             "→ maximize volume without clipping"),
        ]:
            r = tk.Frame(opts, bg=self.BG)
            r.pack(fill="x", pady=4)
            tk.Checkbutton(r, variable=var, text=lbl,
                           font=("Courier New", 10), fg=self.TEXT,
                           bg=self.BG, selectcolor=self.SURFACE,
                           activebackground=self.BG,
                           activeforeground=self.ACCENT).pack(side="left")
            tk.Label(r, text=tip, font=("Courier New", 8),
                     fg=self.MUTED, bg=self.BG).pack(side="left", padx=6)

        self._divider()

        style = ttk.Style(self)
        style.theme_use("clam")
        style.configure("VC.Horizontal.TProgressbar",
                        troughcolor=self.BORDER, background=self.ACCENT,
                        bordercolor=self.BG, lightcolor=self.ACCENT,
                        darkcolor=self.ACCENT)
        ttk.Progressbar(self, variable=self._progress, maximum=100,
                        style="VC.Horizontal.TProgressbar",
                        length=532).pack(padx=24, pady=(12, 4))
        tk.Label(self, textvariable=self._status,
                 font=("Courier New", 9), fg=self.MUTED, bg=self.BG,
                 wraplength=532, justify="left"
                 ).pack(padx=24, anchor="w")

        self._btn = tk.Button(
            self, text="▶  PROCESS",
            font=("Courier New", 13, "bold"),
            fg=self.BG, bg=self.ACCENT,
            activebackground="#00CC8F", activeforeground=self.BG,
            relief="flat", bd=0, cursor="hand2",
            padx=28, pady=12, command=self._start
        )
        self._btn.pack(pady=(18, 28))

    # ── file browsing ──

    def _browse_input(self):
        path = filedialog.askopenfilename(
            title="Select audio or video file",
            filetypes=[
                ("All supported", "*.wav *.mp3 *.flac *.ogg *.aac *.m4a *.aiff "
                                  "*.mp4 *.mov *.avi *.mkv *.wmv *.flv *.webm *.m4v *.ts"),
                ("Audio files",   "*.wav *.mp3 *.flac *.ogg *.aac *.m4a *.aiff"),
                ("Video files",   "*.mp4 *.mov *.avi *.mkv *.wmv *.flv *.webm *.m4v *.ts"),
                ("All files",     "*.*"),
            ]
        )
        if not path:
            return
        self._input_path.set(path)
        base, ext = os.path.splitext(path)

        if is_video(path):
            self._file_type.set("📹  Video file detected — audio will be extracted")
            self._output_path.set(base + "_vocal_clean" + ext)
            self._kv_frame.pack(fill="x", padx=24, pady=(0, 4))
        else:
            self._file_type.set("🎵  Audio file detected")
            self._output_path.set(base + "_vocal_clean.wav")
            self._kv_frame.pack_forget()

        self._status.set("Ready. Click ▶ PROCESS to start.")

    def _browse_output(self):
        inp = self._input_path.get()
        if is_video(inp) and self._keep_video.get():
            ext = os.path.splitext(inp)[1]
            ftypes = [(f"{ext.upper()} video", f"*{ext}"), ("All files", "*.*")]
            defext = ext
        else:
            ftypes = [("WAV audio", "*.wav"), ("All files", "*.*")]
            defext = ".wav"
        path = filedialog.asksaveasfilename(
            title="Save output as",
            defaultextension=defext,
            filetypes=ftypes
        )
        if path:
            self._output_path.set(path)

    # ── processing ──

    def _start(self):
        if not DEPS_OK:
            messagebox.showerror("Missing packages",
                                 "Run: pip install noisereduce librosa soundfile scipy numpy")
            return
        inp = self._input_path.get()
        out = self._output_path.get()
        if not inp:
            messagebox.showwarning("No input", "Please select an input file.")
            return
        if not os.path.isfile(inp):
            messagebox.showerror("Not found", f"File not found:\n{inp}")
            return
        if not out:
            messagebox.showwarning("No output", "Please set an output file path.")
            return
        if is_video(inp) and not MOVIEPY_OK:
            messagebox.showerror(
                "moviepy not installed",
                "Video support requires moviepy.\n\n"
                "Run: pip install moviepy"
            )
            return

        self._btn.config(state="disabled", text="Processing…")
        self._progress.set(0)

        def worker():
            try:
                result = process_audio(
                    input_path=inp,
                    output_path=out,
                    noise_strength=self._strength.get(),
                    apply_bandpass=self._bandpass.get(),
                    apply_normalize=self._normalize.get(),
                    keep_video=self._keep_video.get(),
                    progress_cb=lambda m, p: self.after(
                        0, lambda msg=m, pct=p: (
                            self._status.set(msg),
                            self._progress.set(pct)
                        )
                    )
                )
                self.after(0, lambda: messagebox.showinfo("Done!", result))
            except Exception as exc:
                self.after(0, lambda: messagebox.showerror("Error", str(exc)))
                self.after(0, lambda: self._status.set(f"Error: {exc}"))
            finally:
                self.after(0, lambda: self._btn.config(
                    state="normal", text="▶  PROCESS"))

        threading.Thread(target=worker, daemon=True).start()


if __name__ == "__main__":
    app = VocalCleanerApp()
    app.mainloop()