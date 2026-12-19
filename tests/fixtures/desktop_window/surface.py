"""Resettable P1 test surface in window-local logical units (half-open boxes)."""

import os
from contextlib import ExitStack

from PIL import Image, ImageDraw

from deskagent.control.desktop_session import DesktopSession

WIDTH, HEIGHT = 320, 200
TARGET = (12, 12, 112, 44)
INPUT = (12, 56, 308, 88)
SCROLL = (12, 100, 308, 148)
STATUS = (12, 160, 212, 192)
RESET = (224, 160, 308, 192)
TARGET_COLOR = (36, 107, 170)
HIT_COLOR = (27, 128, 79)


def _contains(box: tuple[int, int, int, int], x: int, y: int) -> bool:
    left, top, right, bottom = box
    return left <= x < right and top <= y < bottom


class Surface:
    """Record effects on the fixture, independently of executor dispatch receipts."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        """Return all controls and feedback to the reproducible starting state."""
        self.hits = 0
        self.text = ""
        self.focused = False
        self.selected_all = False
        self.scroll_offset = 0
        self.status = "ready"

    def click(self, x: int, y: int) -> None:
        """Hit-test a local point; a target click increments the visible count."""
        self.focused = _contains(INPUT, x, y)
        self.selected_all = False
        if _contains(TARGET, x, y):
            self.hits += 1
            self.status = "target"
        elif _contains(RESET, x, y):
            self.reset()
        elif self.focused:
            self.status = "focus"

    def insert(self, text: str) -> None:
        """Insert literal input into the focused field, replacing a selection."""
        if self.focused:
            self.edit(text if self.selected_all else self.text + text)

    def right_click(self, x: int, y: int) -> None:
        """Acknowledge a context click on the known target."""
        if _contains(TARGET, x, y):
            self.focused = self.selected_all = False
            self.status = "right_click"

    def drag(self, start_x: int, start_y: int, end_x: int, end_y: int) -> None:
        """Acknowledge a drag only from the target into the scroll area."""
        if _contains(TARGET, start_x, start_y) and _contains(SCROLL, end_x, end_y):
            self.focused = self.selected_all = False
            self.status = "drop"

    def edit(self, value: str, *, status: str = "input") -> None:
        """Record the value received by the text field after an edit or paste."""
        self.text = value
        self.selected_all = False
        self.status = status

    def backspace(self) -> None:
        """Remove the selection or the character before the synthetic end caret."""
        if self.focused:
            self.edit("" if self.selected_all else self.text[:-1], status="backspace")

    def select_all(self) -> None:
        """Record Command+A only while the input field has focus."""
        if self.focused:
            self.selected_all = True
            self.status = "select_all"

    def scroll(self, x: int, y: int, steps: int) -> None:
        """Scroll the local list by wheel steps (positive up), limited to row 99."""
        if _contains(SCROLL, x, y) and steps:
            self.scroll_offset = max(0, min(99, self.scroll_offset - steps))
            self.status = "scroll"

    def render(self) -> Image.Image:
        """Render the same control layout for synthetic capture and the Tk canvas."""
        image = Image.new("RGB", (WIDTH, HEIGHT), "#e9edf2")
        draw = ImageDraw.Draw(image)
        controls = (
            (TARGET, HIT_COLOR if self.hits else TARGET_COLOR, "Target"),
            (INPUT, "#ffffff", self.text),
            (SCROLL, "#dae5ed", f"Row {self.scroll_offset:02d}"),
            (STATUS, "#f8fafc", f"{self.status}    Hits {self.hits}"),
            (RESET, "#c7ced5", "Reset"),
        )
        for (left, top, right, bottom), fill, label in controls:
            draw.rectangle((left, top, right - 1, bottom - 1), fill=fill)
            # Clip text to its own control (including long synthetic inputs).
            tile = image.crop((left, top, right, bottom))
            ImageDraw.Draw(tile).text((4, 1), label, fill="#101820")
            image.paste(tile, (left, top))
        return image


def run_live_window() -> Surface:
    """Require an opted-in, exclusive user session; interrupt on focus loss."""
    if os.environ.get("DESKAGENT_P1_WINDOW_MANUAL") != "1":
        raise PermissionError("dedicated window requires explicit manual opt-in")

    with DesktopSession(), ExitStack() as cleanup:
        import tkinter as tk

        from PIL import ImageTk

        state = Surface()
        root = tk.Tk()
        cleanup.callback(root.destroy)
        root.title("DeskAgent P1-WINDOW")
        root.resizable(False, False)
        canvas = tk.Canvas(root, width=WIDTH, height=HEIGHT, highlightthickness=0, bd=0)
        canvas.pack()
        canvas_item = canvas.create_image(0, 0, anchor="nw")
        displayed = None
        interrupted = False
        press_point: tuple[int, int] | None = None
        text = tk.StringVar(master=root)
        entry = tk.Entry(canvas, textvariable=text)
        left, top, right, bottom = INPUT
        entry.place(x=left, y=top, width=right - left, height=bottom - top)

        def refresh() -> None:
            nonlocal displayed
            displayed = ImageTk.PhotoImage(state.render(), master=root)
            canvas.itemconfigure(canvas_item, image=displayed)

        def value_changed(*_: str) -> None:
            if text.get() != state.text:
                state.edit(text.get())
                refresh()

        def press(event: tk.Event) -> None:
            nonlocal press_point
            press_point = (event.x, event.y)
            canvas.focus_set()

        def release(event: tk.Event) -> None:
            nonlocal press_point
            if press_point is None:
                return
            x, y = press_point
            press_point = None
            if abs(event.x - x) < 4 and abs(event.y - y) < 4:
                state.click(event.x, event.y)
            else:
                state.drag(x, y, event.x, event.y)
            if text.get() != state.text:
                text.set(state.text)
            refresh()

        def context_click(event: tk.Event) -> None:
            nonlocal press_point
            press_point = None
            state.right_click(event.x, event.y)
            canvas.focus_set()
            refresh()

        def focus_input(_: tk.Event) -> None:
            state.click(INPUT[0], INPUT[1])
            refresh()

        def select_all(_: tk.Event) -> str:
            state.select_all()
            entry.selection_range(0, tk.END)
            refresh()
            return "break"

        def erase(_: tk.Event) -> str:
            if entry.selection_present():
                entry.delete(tk.SEL_FIRST, tk.SEL_LAST)
            else:
                caret = entry.index(tk.INSERT)
                if caret:
                    entry.delete(caret - 1, caret)
            state.edit(text.get(), status="backspace")
            refresh()
            return "break"

        def wheel(event: tk.Event) -> None:
            if event.delta:
                state.scroll(event.x, event.y, 1 if event.delta > 0 else -1)
                refresh()

        def interrupt() -> None:
            nonlocal interrupted
            interrupted = True
            root.quit()

        def focus_out(_: tk.Event) -> None:
            # FocusOut also fires when switching between the Entry and Canvas.
            try:
                focused = root.focus_displayof()
                if focused is not None and focused.winfo_toplevel() is root:
                    return
            except (KeyError, tk.TclError):
                # An unknown or destroyed focus owner cannot retain the reservation.
                pass
            interrupt()

        def left_toplevel(event: tk.Event) -> None:
            if event.widget is root:
                interrupt()

        text.trace_add("write", value_changed)
        entry.bind("<ButtonPress-1>", focus_input)
        entry.bind("<FocusIn>", focus_input)
        entry.bind("<Command-a>", select_all)
        entry.bind("<BackSpace>", erase)
        canvas.bind("<ButtonPress-1>", press)
        canvas.bind("<ButtonRelease-1>", release)
        # Aqua maps the physical right button to 2; other Tk backends use 3.
        aqua = root.tk.call("tk", "windowingsystem") == "aqua"
        canvas.bind("<Button-2>" if aqua else "<Button-3>", context_click)
        if aqua:
            canvas.bind("<Control-Button-1>", context_click)
        canvas.bind("<MouseWheel>", wheel)
        root.protocol("WM_DELETE_WINDOW", root.quit)
        root.bind("<FocusOut>", focus_out)
        root.bind("<Deactivate>", left_toplevel)
        root.bind("<Unmap>", left_toplevel)
        refresh()
        root.mainloop()
        if interrupted:
            raise InterruptedError("dedicated window lost focus or visibility")
        return state
