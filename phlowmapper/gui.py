"""The window: a list of songs, a few choices, and one button for all of them."""
from __future__ import annotations

import json
import os
import queue
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, simpledialog, ttk

from .audio import MUSIC
from .batch import DEFAULT_WORKERS, Job, Settings, make_all
from .game import HOME, find_game, is_game
from .mapper import DIFFICULTIES

SETTINGS = HOME / "settings.json"
STEPS = {"Reading": 10, "Listening": 25, "Placing": 50, "Writing": 75}


class App:
    def __init__(self, root: tk.Tk, out: Path, songs: list[Path] = ()):
        self.root, self.out = root, Path(out)
        self.jobs: dict[str, Job] = {}          # table row -> song
        self.logs: dict[str, list[str]] = {}
        self.messages: queue.Queue = queue.Queue()
        self.stop = threading.Event()
        self.busy = False
        saved = self.load()
        game = Path(saved["game"]) if saved.get("game") else find_game()

        root.title("PhlowMapper")
        root.geometry("900x680")
        root.minsize(860, 610)
        ttk.Style().configure("Treeview", rowheight=24)
        ttk.Style().configure("Go.TButton", font=("Segoe UI", 11, "bold"), padding=8)
        box = ttk.Frame(root, padding=14)
        box.pack(fill="both", expand=True)

        row = ttk.Frame(box)
        row.pack(fill="x")
        self.edit_buttons = [
            ttk.Button(row, text="Add songs...", command=self.choose_files),
            ttk.Button(row, text="Add folder...", command=self.choose_folder),
            ttk.Button(row, text="Set BPM...", command=self.set_bpm),
            ttk.Button(row, text="Remove", command=self.remove),
            ttk.Button(row, text="Clear", command=self.clear)]
        for b in self.edit_buttons:
            b.pack(side="left", padx=(0, 6))
        self.count = ttk.Label(row, text="")
        self.count.pack(side="right")

        # The bottom parts are packed first so a small window never hides the button.
        foot = ttk.Frame(box)
        foot.pack(side="bottom", fill="x", pady=(10, 0))
        self.go = ttk.Button(foot, text="Make maps", style="Go.TButton", command=self.start)
        self.go.pack(side="left")
        self.halt = ttk.Button(foot, text="Stop", command=self.stop_now, state="disabled")
        self.halt.pack(side="left", padx=8)
        ttk.Button(foot, text="Open maps folder", command=self.open_out).pack(side="left")
        self.bar = ttk.Progressbar(foot, maximum=100)
        self.bar.pack(side="left", fill="x", expand=True, padx=(12, 0))

        opts = ttk.LabelFrame(box, text="Options", padding=10)
        opts.pack(side="bottom", fill="x", pady=(10, 0))
        row = ttk.Frame(opts)
        row.pack(fill="x")
        ttk.Label(row, text="Difficulties:", width=16).pack(side="left")
        self.ticks = {}
        for name, d in DIFFICULTIES.items():
            self.ticks[name] = tk.BooleanVar(value=name in saved.get("difficulties", DIFFICULTIES))
            ttk.Checkbutton(row, text=d.label, variable=self.ticks[name]).pack(side="left", padx=(0, 12))

        row = ttk.Frame(opts)
        row.pack(fill="x", pady=(6, 0))
        ttk.Label(row, text="Also place:", width=16).pack(side="left")
        self.also = {}
        for part in ("walls", "bombs", "chains"):
            self.also[part] = tk.BooleanVar(value=saved.get(part, True))
            ttk.Checkbutton(row, text=part.capitalize(), variable=self.also[part]).pack(side="left", padx=(0, 12))

        row = ttk.Frame(opts)
        row.pack(fill="x", pady=6)
        ttk.Label(row, text="Amount of notes:", width=16).pack(side="left")
        ttk.Label(row, text="fewer").pack(side="left")
        self.density = tk.DoubleVar(value=saved.get("density", 1.0))
        ttk.Scale(row, from_=0.6, to=1.4, variable=self.density, length=180).pack(side="left", padx=6)
        ttk.Label(row, text="more").pack(side="left")
        self.workers = tk.IntVar(value=saved.get("workers", DEFAULT_WORKERS))
        ttk.Spinbox(row, from_=1, to=max(1, (os.cpu_count() or 2) - 1), width=4, state="readonly",
                    textvariable=self.workers).pack(side="right")
        ttk.Label(row, text="Songs at the same time:").pack(side="right", padx=6)

        row = ttk.Frame(opts)
        row.pack(fill="x")
        self.install = tk.BooleanVar(value=bool(game) and saved.get("install", True))
        ttk.Checkbutton(row, text="Put into Beat Saber:", variable=self.install).pack(side="left")
        self.game = tk.StringVar(value=str(game or ""))
        ttk.Entry(row, textvariable=self.game).pack(side="left", fill="x", expand=True, padx=6)
        ttk.Button(row, text="Browse...", command=self.choose_game).pack(side="left")
        row = ttk.Frame(opts)
        row.pack(fill="x", pady=(6, 0))
        self.link = tk.BooleanVar(value=saved.get("link", True))
        ttk.Checkbutton(row, text="Link songs in a playlist:", variable=self.link).pack(side="left")
        self.playlist = tk.StringVar(value=saved.get("playlist", "PhlowMapper"))
        ttk.Entry(row, textvariable=self.playlist, width=32).pack(side="left", padx=6)

        self.log = tk.Text(box, height=8, wrap="word", state="disabled", font=("Consolas", 9))
        self.log.pack(side="bottom", fill="x", pady=(10, 0))

        table = ttk.Frame(box)
        table.pack(fill="both", expand=True, pady=(10, 0))
        self.table = ttk.Treeview(table, columns=("song", "bpm", "state"), show="headings", height=6)
        for col, text, width, grow in (("song", "Song", 420, True), ("bpm", "BPM", 80, False),
                                       ("state", "Status", 300, True)):
            self.table.heading(col, text=text, anchor="w")
            self.table.column(col, width=width, stretch=grow)
        self.table.tag_configure("done", foreground="#1a7f37")
        self.table.tag_configure("failed", foreground="#c62828")
        scroll = ttk.Scrollbar(table, command=self.table.yview)
        self.table.configure(yscrollcommand=scroll.set)
        scroll.pack(side="right", fill="y")
        self.table.pack(side="left", fill="both", expand=True)
        self.table.bind("<<TreeviewSelect>>", lambda _: self.show_log())
        self.table.bind("<Delete>", lambda _: self.remove())
        self.table.bind("<Double-1>", lambda _: self.set_bpm())

        root.protocol("WM_DELETE_WINDOW", self.close)
        self.add(songs)
        root.after(100, self.poll)

    # ---- the list ----

    def add(self, songs) -> None:
        have = {j.song for j in self.jobs.values()}
        for song in songs:
            song = Path(song)
            if song not in have:
                have.add(song)
                row = self.table.insert("", "end", values=(song.name, "auto", "Ready"))
                self.jobs[row], self.logs[row] = Job(song), []
        self.refresh()

    def refresh(self) -> None:
        n = len(self.jobs)
        self.count["text"] = "Add some songs to begin" if n == 0 else f"{n} song{'s' * (n != 1)}"
        idle = "disabled" if self.busy else "normal"
        for b in self.edit_buttons:
            b["state"] = idle
        self.go["state"] = "normal" if n and not self.busy else "disabled"
        self.halt["state"] = "normal" if self.busy else "disabled"

    def choose_files(self) -> None:
        self.add(filedialog.askopenfilenames(
            title="Add songs", filetypes=[("Music", " ".join("*" + m for m in MUSIC)), ("All files", "*.*")]))

    def choose_folder(self) -> None:
        folder = filedialog.askdirectory(title="Add every song in a folder")
        if folder:
            from .__main__ import find_songs
            self.add(find_songs([Path(folder)]))

    def choose_game(self) -> None:
        folder = filedialog.askdirectory(title="Where is Beat Saber?")
        if folder:
            self.game.set(str(Path(folder)))
            self.install.set(True)

    def remove(self) -> None:
        if not self.busy:
            for row in self.table.selection():
                self.table.delete(row)
                del self.jobs[row], self.logs[row]
            self.refresh()

    def clear(self) -> None:
        self.table.selection_set(self.table.get_children())
        self.remove()

    def set_bpm(self) -> None:
        rows = self.table.selection()
        if not rows or self.busy:
            return
        text = simpledialog.askstring("BPM", "BPM of the selected songs\n(empty = find it automatically):",
                                      parent=self.root)
        if text is None:
            return
        try:
            bpm = float(text.replace(",", ".")) if text.strip() else None
            if bpm is not None and not 40 <= bpm <= 300:
                raise ValueError
        except ValueError:
            messagebox.showerror("BPM", "Please enter a number between 40 and 300.")
            return
        for row in rows:
            self.jobs[row].bpm = bpm
            self.table.set(row, "bpm", "auto" if bpm is None else f"{bpm:g}")

    def show_log(self) -> None:
        rows = self.table.selection()
        if rows:
            self.write("\n".join(self.logs[rows[0]]))

    def write(self, text: str) -> None:
        self.log["state"] = "normal"
        self.log.delete("1.0", "end")
        self.log.insert("end", text)
        self.log.see("end")
        self.log["state"] = "disabled"

    # ---- working ----

    def start(self) -> None:
        names = [n for n, v in self.ticks.items() if v.get()]
        game = Path(self.game.get().strip()) if self.install.get() else None
        if not names:
            messagebox.showerror("Difficulties", "Tick at least one difficulty.")
            return
        if game and not is_game(game):
            messagebox.showerror("Beat Saber", "Beat Saber.exe is not in that folder.\n"
                                 "Choose the right folder or untick 'Put into Beat Saber'.")
            return
        self.save()
        self.rows = list(self.jobs)
        self.part = {row: 0 for row in self.rows}
        for row in self.rows:
            self.logs[row] = []
            self.table.item(row, tags=())
            self.table.set(row, "state", "Waiting")
        settings = Settings(self.out, names, *(v.get() for v in self.also.values()),
                            round(self.density.get(), 2), None, game,
                            self.playlist.get().strip() if self.link.get() else "", self.workers.get())
        self.stop.clear()
        self.busy = True
        self.bar["value"] = 0
        self.refresh()
        threading.Thread(target=self.work, args=(list(self.jobs.values()), settings), daemon=True).start()

    def work(self, jobs: list[Job], settings: Settings) -> None:
        try:
            summary = make_all(jobs, settings, lambda *m: self.messages.put(m), self.stop)
            self.messages.put((-1, "end", summary))
        except Exception as exc:
            self.messages.put((-1, "crash", str(exc) or type(exc).__name__))

    def stop_now(self) -> None:
        self.stop.set()
        self.halt["state"] = "disabled"

    def poll(self) -> None:
        while not self.messages.empty():
            number, kind, data = self.messages.get()
            if number < 0:
                self.finish(kind, data)
                continue
            row = self.rows[number]
            if kind == "log":
                self.logs[row].append(data)
                word = data.split()[0]
                if word in STEPS:
                    self.part[row] = STEPS[word]
                    self.table.set(row, "state", data)
            else:
                self.part[row] = 100
                ok = kind == "done"
                if ok:
                    self.table.set(row, "bpm", f"{data.bpm:g}")
                    text = f"Done - {len(data.report.stats)} difficulties"
                    if data.report.problems:
                        text += f", {len(data.report.problems)} warnings"
                else:
                    text = data
                    self.logs[row].append(f"ERROR: {data}")
                self.table.set(row, "state", text)
                self.table.item(row, tags=(kind,))
            self.bar["value"] = sum(self.part.values()) / len(self.part)
            if row in self.table.selection():
                self.show_log()
        self.root.after(100, self.poll)

    def finish(self, kind: str, data) -> None:
        self.busy = False
        self.refresh()
        if kind == "crash":
            self.write(f"Something went wrong: {data}")
            return
        lines = [f"{len(data.done)} of {len(self.rows)} songs done."]
        if data.failed:
            lines.append(f"{len(data.failed)} not made - click a red song to see why.")
        if data.playlist:
            lines.append(f"Playlist: {data.playlist}")
        if data.playlist_problem:
            lines.append(f"Playlist not made: {data.playlist_problem}")
        if self.install.get() and data.done:
            lines.append("The songs are in Beat Saber under Custom Levels (restart it if it is running).")
        lines.append("Click a song to see its details.")
        self.table.selection_set(())
        self.write("\n".join(lines))

    # ---- odds and ends ----

    def open_out(self) -> None:
        self.out.mkdir(parents=True, exist_ok=True)
        os.startfile(self.out)

    def load(self) -> dict:
        try:
            data = json.loads(SETTINGS.read_text("utf-8"))
            return data if isinstance(data, dict) else {}
        except (OSError, ValueError):
            return {}

    def save(self) -> None:
        data = {"difficulties": [n for n, v in self.ticks.items() if v.get()],
                **{part: v.get() for part, v in self.also.items()},
                "density": self.density.get(), "workers": self.workers.get(), "install": self.install.get(),
                "game": self.game.get(), "link": self.link.get(), "playlist": self.playlist.get()}
        try:
            SETTINGS.write_text(json.dumps(data, indent=1), "utf-8")
        except OSError:
            pass

    def close(self) -> None:
        if self.busy and not messagebox.askyesno(
                "Still working", "Maps are still being made. Finish the current ones and close?"):
            return
        self.stop.set()
        self.root.destroy()


def run(out: Path, songs: list[Path] = ()) -> None:
    root = tk.Tk()
    App(root, out, songs)
    root.mainloop()
