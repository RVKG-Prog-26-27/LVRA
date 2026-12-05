"""
Adds the problem-report navigation (report_nav.py) to verity_labels.py. Run once from latvian_htr/:

    python install_report_navigator.py

It makes 6 small edits, each at an exact place. If any place is not found (the file was changed), NOTHING is
written and the script says which one failed. Running it twice is safe. Undo with: git checkout verity_labels.py
"""
import sys
from pathlib import Path

TARGET = Path(__file__).resolve().parent / "verity_labels.py"

EDITS = [
    # (name, old, new)
    ("import",
     'from pathlib import Path\n',
     'from pathlib import Path\n\nfrom report_nav import ReportNavigator   # problem list from check_labels.py (F3 / F4)\n'),

    ("create navigator (end of App.__init__)",
     '        self.init_stars()\n        self.animate_stars()\n        self.load_current()\n',
     '        self.report = ReportNavigator(self, globals())\n'
     '        self.init_stars()\n        self.animate_stars()\n        self.load_current()\n'),

    ("buttons",
     '        self.hints.pack(fill="both", expand=True, pady=(4, 0))\n',
     '        self.hints.pack(fill="both", expand=True, pady=(4, 0))\n'
     '        report_row = tk.Frame(notes, bg=PANEL)\n'
     '        report_row.pack(fill="x", pady=(6, 0))\n'
     '        make_button(report_row, "Problems (F4)", lambda: self.report.open_panel()).pack(side="left", padx=(0, 6))\n'
     '        make_button(report_row, "Next problem (F3)", lambda: self.report.next_problem(1)).pack(side="left")\n'),

    ("hint text",
     r'''            "Media slots: click - next, right click - random",''' + "\n",
     r'''            "Media slots: click - next, right click - random\n"''' + "\n"
     r'''            "F3 / Shift+F3 - next / prev problem    F4 - problem list",''' + "\n"),

    ("key bindings",
     '            w.bind("<Control-minus>", lambda e: self.zoom_center(1 / ZOOM_STEP))\n',
     '            w.bind("<Control-minus>", lambda e: self.zoom_center(1 / ZOOM_STEP))\n'
     '            w.bind("<F3>", lambda e: self.report.next_problem(1))\n'
     '            w.bind("<Shift-F3>", lambda e: self.report.next_problem(-1))\n'
     '            w.bind("<F4>", lambda e: self.report.open_panel())\n'),

    ("show the problem of the opened line (end of load_current)",
     '        self.save_progress()\n\n    def get_image(self):\n',
     '        self.save_progress()\n        self.report.on_load()\n\n    def get_image(self):\n'),
]


def main():
    if not TARGET.exists():
        sys.exit(f"{TARGET} not found: run this script from the latvian_htr folder.")
    raw = TARGET.read_bytes().decode("utf-8")
    if "ReportNavigator" in raw:
        print("Already installed, nothing to do.")
        return
    crlf = "\r\n" in raw
    text = raw.replace("\r\n", "\n")
    for name, old, new in EDITS:
        n = text.count(old)
        if n != 1:
            sys.exit(f"FAILED at '{name}': the expected text was found {n} times (needs exactly 1). "
                     "Nothing was changed.")
        text = text.replace(old, new)
    if crlf:
        text = text.replace("\n", "\r\n")
    TARGET.write_bytes(text.encode("utf-8"))
    print(f"Done: {len(EDITS)} edits in {TARGET.name}. Start the tool and press F4.")


if __name__ == "__main__":
    main()
