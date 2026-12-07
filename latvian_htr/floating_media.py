"""
Floating media windows for verity_labels.py (installed by install_floating_media.py).

Every GIF / picture / video lives in its own small window inside the left panel:
  * drag the title bar - move the window
  * drag the corner "◢"  - resize it
  * "✕"                  - close it
  * "＋ Media window"    - open a new one (button in the left panel)
  * click in the window  - next file, right click - random file (as before)
The windows are always BEHIND the text field, the buttons and the hints: if you drag a window under them,
it is hidden there. A window can only be seen in the free space of the left panel.
A closed window is hidden and reused by the next "new window" (nothing is destroyed, so no background errors).
"""
import random
import tkinter as tk

MIN_W, MIN_H, TITLE_H = 120, 90, 22


class FloatWin:
    def __init__(self, desk, g):
        self.desk, self.g = desk, g
        self.x = self.y = 0
        self.w, self.h = 240, 150
        self._d = self._r = None
        self.frame = tk.Frame(desk.parent, bg=g["PANEL_BORDER"], highlightthickness=1,
                              highlightbackground=g["ACCENT"], highlightcolor=g["ACCENT"])
        self.frame.pack_propagate(False)

        bar = tk.Frame(self.frame, bg=g["BTN_BG"], height=TITLE_H, cursor="fleur")
        bar.pack(side="top", fill="x")
        bar.pack_propagate(False)
        self.title = tk.Label(bar, text="", bg=g["BTN_BG"], fg=g["MUTED"], font=("Segoe UI", 8),
                              anchor="w", cursor="fleur")
        self.title.pack(side="left", fill="x", expand=True, padx=6)
        close = tk.Label(bar, text="✕", bg=g["BTN_BG"], fg=g["FG"], font=("Segoe UI", 9, "bold"),
                         padx=9, cursor="hand2")
        close.pack(side="right", fill="y")
        close.bind("<Button-1>", lambda e: desk.close(self))
        close.bind("<Enter>", lambda e: close.config(bg=g["ERR_COLOR"], fg="white"))
        close.bind("<Leave>", lambda e: close.config(bg=g["BTN_BG"], fg=g["FG"]))
        for w in (bar, self.title):
            w.bind("<ButtonPress-1>", self._press)
            w.bind("<B1-Motion>", self._drag)

        body = tk.Frame(self.frame, bg=g["PANEL"])
        body.pack(fill="both", expand=True)
        self.slot = g["MediaSlot"](body, desk.app.scan_prikol, self.changed, mode="stretch")
        self.slot.frame.pack(fill="both", expand=True)

        grip = tk.Label(self.frame, text="◢", bg=g["PANEL"], fg=g["MUTED"], font=("Segoe UI", 9),
                        cursor="size_nw_se")
        grip.place(relx=1.0, rely=1.0, anchor="se")
        grip.lift()
        grip.bind("<ButtonPress-1>", self._gpress)
        grip.bind("<B1-Motion>", self._gdrag)

    # --- geometry ---
    def clamp(self):
        pw = max(self.desk.parent.winfo_width(), 200)
        ph = max(self.desk.parent.winfo_height(), 200)
        self.w = max(MIN_W, min(self.w, pw))
        self.h = max(MIN_H, min(self.h, ph))
        self.x = max(-self.w + 60, min(self.x, pw - 60))      # the title bar always stays reachable
        self.y = max(0, min(self.y, ph - TITLE_H))

    def show(self):
        self.clamp()
        self.frame.place(x=int(self.x), y=int(self.y), width=int(self.w), height=int(self.h))

    def changed(self):
        p = self.slot.path
        self.title.config(text=p.name if p else "no file")

    # --- mouse ---
    def _press(self, e):
        self.desk.raise_win(self)
        self._d = (e.x_root - self.x, e.y_root - self.y)

    def _drag(self, e):
        if self._d:
            self.x, self.y = e.x_root - self._d[0], e.y_root - self._d[1]
            self.show()

    def _gpress(self, e):
        self.desk.raise_win(self)
        self._r = (e.x_root, e.y_root, self.w, self.h)

    def _gdrag(self, e):
        if self._r:
            x0, y0, w0, h0 = self._r
            self.w, self.h = w0 + e.x_root - x0, h0 + e.y_root - y0
            self.show()


class FloatingDesk:
    def __init__(self, app, parent, g):
        self.app, self.parent, self.g = app, parent, g
        self.wins = []        # open windows, bottom -> top
        self.pool = []        # closed (hidden) windows, reused by open()
        self.slots = []       # the MediaSlots of the open windows
        parent.after(400, self.open_default)

    def sink(self):
        """Keep every window BELOW all other widgets of the panel; the windows keep their order among themselves."""
        for w in reversed(self.wins):
            w.frame.lower()

    def raise_win(self, win):
        if win in self.wins:
            self.wins.remove(win)
            self.wins.append(win)
        self.sink()

    def open(self, x=None, y=None, w=240, h=150):
        win = self.pool.pop() if self.pool else FloatWin(self, self.g)
        files = self.app.scan_prikol()
        shown = {o.slot.path for o in self.wins}
        free = [p for p in files if p not in shown] or files
        n = len(self.wins)
        pw = max(self.parent.winfo_width(), 400)
        win.w, win.h = w, h
        win.x = pw - w - 10 - 26 * (n % 6) if x is None else x
        win.y = 8 + 26 * (n % 6) if y is None else y
        win.slot.set_file(random.choice(free) if free else None)
        win.changed()
        self.wins.append(win)
        self.slots.append(win.slot)
        win.show()
        self.sink()
        return win

    def close(self, win):
        win.slot.set_file(None)              # stops the video / GIF thread
        win.frame.place_forget()
        if win in self.wins:
            self.wins.remove(win)
        if win.slot in self.slots:
            self.slots.remove(win.slot)
        self.pool.append(win)

    def open_default(self):
        """Three small windows in the free space at the top right and one bigger one at the bottom right."""
        pw, ph = max(self.parent.winfo_width(), 600), max(self.parent.winfo_height(), 500)
        self.open(pw - 230, 0, 220, 140)
        self.open(pw - 460, 0, 220, 140)
        self.open(pw - 690, 0, 220, 140) if pw > 800 else None
        self.open(pw - 330, ph - 230, 320, 220)
