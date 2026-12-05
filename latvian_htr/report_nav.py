"""
Navigation through the problems found by check_labels.py, for verity_labels.py.

What it gives you inside verity_labels.py:
  * F3 / Shift+F3   jump to the next / previous line that has a problem
  * F4              a list of all problems (double click or Enter = go to that line), a filter by kind of problem,
                    "Open report...", "Re-run check" (saves labels.csv, runs check_labels.py --ctc, reloads)
  * the status line shows the problem of the line you are on (when the line is fixed, the problem disappears
    from the list by itself: every problem is checked again against the CURRENT text)
The report is read automatically at start (if it exists) from REPORT_PATH of verity_labels.py:
latvian_htr/labels_check_report.csv for the real data, labels_check_report_test.csv for the test set.
It is installed into verity_labels.py by install_report_navigator.py (no manual editing needed).
"""
import csv
import os
import subprocess
import sys
import tkinter as tk
from collections import Counter
from pathlib import Path
from tkinter import filedialog, messagebox

from alphabet import CHAR_TO_IDX, STRIKE_MARK

TARGET_HEIGHT = 64
REPORT_NAME = "labels_check_report.csv"
NOT_NAVIGABLE = {"orphan_image"}     # an image without a row in labels.csv: there is no line to jump to


class ReportNavigator:
    def __init__(self, app, g):
        """app: the verity_labels App; g: globals() of verity_labels.py (colours, paths, make_button, Image)."""
        self.app, self.g = app, g
        self.path = Path(g.get("REPORT_PATH") or Path(g["BASE"]) / REPORT_NAME)
        self.items = []                  # (kind, filename, detail) from the report
        self.not_navigable = Counter()
        self.kind_filter = "all"
        self.win = None
        self.shown = []                  # what the list shows: (row index, kind, detail)
        self._widths = {}
        self._shown_status = False
        self._note = ""
        if self.path.exists():
            self.load(self.path, quiet=True)

    # ------------------------------------------------------------ report
    def load(self, path, quiet=False):
        try:
            with open(path, encoding="utf-8-sig", newline="") as f:
                reader = csv.DictReader(f)
                if not reader.fieldnames or "problem" not in reader.fieldnames or "filename" not in reader.fieldnames:
                    raise ValueError("this is not a check_labels.py report (columns: problem, filename, detail)")
                rows = [(r["problem"], r["filename"], r.get("detail") or "") for r in reader]
        except Exception as ex:
            if not quiet:
                messagebox.showerror("Report", f"Could not read the report:\n{ex}")
            return False
        self.path = Path(path)
        self.items = [r for r in rows if r[0] not in NOT_NAVIGABLE]
        self.not_navigable = Counter(r[0] for r in rows if r[0] in NOT_NAVIGABLE)
        self.kind_filter = "all"
        probs = self.problems(False)
        if not quiet:
            n_rows = len({i for i, _, _ in probs})
            self.app.set_status(f"Report loaded: {len(probs)} open problems in {n_rows} lines. "
                                "F3 - next problem, F4 - list.", self.g["OK_COLOR"])
        self.refresh(probs)
        return True

    # ------------------------------------------------------------ checking against the current text
    def image_path(self, fn):
        return os.path.join(self.g["FOLDER"], fn)

    def width64(self, fn):
        """Width of the image after scaling to height 64 (None if it cannot be read). Cached by modification time."""
        p = self.image_path(fn)
        try:
            mtime = os.path.getmtime(p)
        except OSError:
            return None
        hit = self._widths.get(fn)
        if hit and hit[0] == mtime:
            return hit[1]
        try:
            with self.g["Image"].open(p) as im:
                w, h = im.size
            val = max(1, int(w * (TARGET_HEIGHT / h)))
        except Exception:
            val = None
        self._widths[fn] = (mtime, val)
        return val

    def check(self, kind, fn, text, n_rows, detail):
        """Is this problem still there? Returns the (fresh) detail text, or None when it is fixed."""
        if kind == "unknown_char":
            bad = sorted({c for c in text if c not in CHAR_TO_IDX})
            return ", ".join(f"{c!r} U+{ord(c):04X}" for c in bad) if bad else None
        if kind == "glued_mark":
            bad = [t for t in text.split() if STRIKE_MARK in t and t != STRIKE_MARK]
            return ", ".join(repr(t) for t in bad) if bad else None
        if kind == "empty_text":
            return "" if not text.strip() else None
        if kind == "edge_space":
            return detail if text != text.strip() else None
        if kind == "double_space":
            return "" if "  " in text else None
        if kind == "line_break":
            return "" if ("\n" in text or "\r" in text) else None
        if kind == "duplicate":
            return detail if n_rows > 1 else None
        if kind == "missing_image":
            return detail if not os.path.exists(self.image_path(fn)) else None
        if kind == "unreadable_image":
            return detail if os.path.exists(self.image_path(fn)) and self.width64(fn) is None else None
        if kind.startswith("ctc_too_short_x"):
            w = self.width64(fn)
            if w is None or not text:
                return None
            need = len(text) + sum(a == b for a, b in zip(text, text[1:]))
            t = max(w // int(kind[-1]), 1)
            return f"T={t}, needed>={need}" if t < need else None
        return detail                                    # a kind this version does not know: keep it

    def problems(self, use_filter=True):
        """All problems that are still open: [(row index, kind, detail)] in the order of labels.csv."""
        rows = self.app.rows
        index = {}
        for i, (fn, _t) in enumerate(rows):
            index.setdefault(fn, []).append(i)
        out, seen = [], set()
        for kind, fn, detail in self.items:
            if use_filter and self.kind_filter != "all" and kind != self.kind_filter:
                continue
            idxs = index.get(fn, [])
            for i in idxs:
                if (i, kind) in seen:
                    continue
                d = self.check(kind, fn, rows[i][1], len(idxs), detail)
                if d is not None:
                    seen.add((i, kind))
                    out.append((i, kind, d))
        out.sort(key=lambda p: p[0])
        return out

    # ------------------------------------------------------------ main window hooks
    def on_load(self):
        """Called by verity_labels.load_current(): shows the problems of the line that was just opened."""
        if not self.items:
            return
        app = self.app
        probs = self.problems(False)
        rows = sorted({i for i, _, _ in probs})
        mine = [(k, d) for i, k, d in probs if i == app.idx]
        if mine:
            what = "; ".join(f"{k}: {d}" if d else k for k, d in mine)
            note = f"  [{self._note}]" if self._note else ""
            app.set_status(f"⚠ {rows.index(app.idx) + 1}/{len(rows)}  {what}   (F3 next){note}", self.g["ERR_COLOR"])
            self._shown_status = True
        elif self._shown_status:
            app.set_status("")
            self._shown_status = False
        self._note = ""
        self.refresh(probs)

    def next_problem(self, step=1):
        app = self.app
        if not self.items:
            self.open_panel()
            return "break"
        app.commit_text()
        rows = sorted({i for i, _, _ in self.problems(True)})
        if not rows:
            app.set_status("No open problems in this report.", self.g["OK_COLOR"])
            return "break"
        if step > 0:
            after = [i for i in rows if i > app.idx]
            target, wrapped = (after[0], False) if after else (rows[0], True)
        else:
            before = [i for i in rows if i < app.idx]
            target, wrapped = (before[-1], False) if before else (rows[-1], True)
        if wrapped:
            self._note = "wrapped around"
        self.jump(target)
        return "break"

    def jump(self, row):
        app = self.app
        app.commit_text()
        app.idx = max(0, min(row, len(app.rows) - 1))
        app.load_current()                     # calls on_load() -> status + list refresh

    # ------------------------------------------------------------ the list window
    def win_alive(self):
        return self.win is not None and self.win.winfo_exists()

    def open_panel(self, _event=None):
        if self.win_alive():
            self.win.lift()
            self.refresh()
            return "break"
        g, root = self.g, self.app.root
        win = self.win = tk.Toplevel(root, bg=g["PANEL"], padx=12, pady=10)
        win.title("Problems (check report)")
        win.geometry("860x540")
        win.protocol("WM_DELETE_WINDOW", self.close_panel)
        win.bind("<Escape>", lambda e: self.close_panel())

        top = tk.Frame(win, bg=g["PANEL"])
        top.pack(fill="x")
        self.info = tk.Label(top, text="", bg=g["PANEL"], fg=g["MUTED"], font=("Segoe UI", 10), anchor="w")
        self.info.pack(side="left", fill="x", expand=True)
        self.filter_var = tk.StringVar(value="all")
        self.menu = tk.OptionMenu(top, self.filter_var, "all")
        self.menu.config(bg=g["BTN_BG"], fg=g["FG"], activebackground=g["ACCENT"], activeforeground="white",
                         highlightthickness=0, bd=0, font=("Segoe UI", 10))
        self.menu["menu"].config(bg=g["BTN_BG"], fg=g["FG"], activebackground=g["ACCENT"], activeforeground="white")
        self.menu.pack(side="right")

        body = tk.Frame(win, bg=g["PANEL"])
        body.pack(fill="both", expand=True, pady=8)
        self.lb = tk.Listbox(body, font=("Consolas", 10), bg=g["INPUT_BG"], fg=g["FG"], selectbackground=g["ACCENT"],
                             selectforeground="white", activestyle="none", relief="flat", highlightthickness=0,
                             exportselection=False)
        sb = tk.Scrollbar(body, command=self.lb.yview)
        self.lb.config(yscrollcommand=sb.set)
        sb.pack(side="right", fill="y")
        self.lb.pack(side="left", fill="both", expand=True)
        self.lb.bind("<Double-Button-1>", self.on_pick)
        self.lb.bind("<Return>", self.on_pick)

        bar = tk.Frame(win, bg=g["PANEL"])
        bar.pack(fill="x")
        g["make_button"](bar, "Open report...", self.open_dialog).pack(side="left", padx=(0, 6))
        g["make_button"](bar, "Re-run check", self.rerun).pack(side="left", padx=(0, 6))
        g["make_button"](bar, "Refresh", lambda: self.refresh()).pack(side="left")
        g["make_button"](bar, "Close", self.close_panel).pack(side="right")
        self.refresh()
        return "break"

    def close_panel(self):
        if self.win_alive():
            self.win.destroy()
        self.win = None

    def set_filter(self, kind):
        self.kind_filter = kind
        self.refresh()

    def refresh(self, probs=None):
        if not self.win_alive():
            return
        if probs is None:
            probs = self.problems(False)
        counts = Counter(k for _, k, _ in probs)
        options = [(f"all ({len(probs)})", "all")] + [(f"{k} ({n})", k) for k, n in sorted(counts.items())]
        if self.kind_filter != "all" and self.kind_filter not in counts:
            self.kind_filter = "all"
        menu = self.menu["menu"]
        menu.delete(0, "end")
        for label, kind in options:
            menu.add_command(label=label, command=lambda k=kind: self.set_filter(k))
        self.filter_var.set(next(label for label, kind in options if kind == self.kind_filter))

        self.shown = [p for p in probs if self.kind_filter == "all" or p[1] == self.kind_filter]
        self.lb.delete(0, "end")
        for i, kind, detail in self.shown:
            self.lb.insert("end", f"{i + 1:>6}  {self.app.rows[i][0]:<24}{kind:<20}{detail}")
        # select the entry of the line you are on (or the next one), so the list follows your work
        target = next((n for n, p in enumerate(self.shown) if p[0] >= self.app.idx), None)
        if target is None and self.shown:
            target = len(self.shown) - 1
        if target is not None:
            self.lb.selection_set(target)
            self.lb.see(target)
        extra = f"   ({sum(self.not_navigable.values())} orphan images are not listed)" if self.not_navigable else ""
        self.info.config(text=f"{len(self.shown)} open problems · {self.path.name}{extra}")

    def on_pick(self, _event=None):
        sel = self.lb.curselection()
        if sel:
            self.jump(self.shown[sel[0]][0])
            self.app.root.focus_force()
            self.app.text.focus_set()
        return "break"

    def open_dialog(self):
        path = filedialog.askopenfilename(parent=self.win, initialdir=str(self.path.parent), title="Open report",
                                          filetypes=[("CSV", "*.csv"), ("All files", "*.*")])
        if path:
            self.load(path)

    def rerun(self):
        """Saves labels.csv, runs check_labels.py --ctc on the open data set and loads the new report."""
        app, base = self.app, Path(self.g["BASE"])
        script = base / "check_labels.py"
        if not script.exists():
            messagebox.showerror("Check", f"{script} not found.")
            return
        app.commit_text()
        if app.dirty:
            app.save()
        data = Path(self.g.get("FOLDER_CSV") or base / "data" / "real_dataset")
        report = Path(self.g.get("REPORT_PATH") or base / REPORT_NAME)
        app.set_status(f"Running check_labels.py --ctc on {data.name} ...")
        app.root.update_idletasks()
        env = dict(os.environ, PYTHONIOENCODING="utf-8")
        try:
            res = subprocess.run([sys.executable, str(script), "--ctc", "--data", str(data), "--report", str(report)],
                                 cwd=str(base), capture_output=True, text=True, encoding="utf-8", errors="replace",
                                 env=env, timeout=900)
        except Exception as ex:
            messagebox.showerror("Check", f"Could not run check_labels.py:\n{ex}")
            return
        if res.returncode not in (0, 1):                  # 1 = problems found (normal), anything else = a crash
            messagebox.showerror("Check", (res.stderr or res.stdout or "check_labels.py failed")[-1500:])
            return
        self.load(report)
