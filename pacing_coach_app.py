#!/usr/bin/env python3
"""
Pacing Risk Coach - command-line application
=============================================

What this file is
-----------------
The *application* layer of the project. The notebook trains and evaluates the models and exports them to
`pacing_coach_models.joblib`; this script only LOADS that bundle and talks to a user:

    user input (sex + cumulative split times)  ->  models  ->  forecast, risk level and advice on screen

Why it is a separate script (design decisions)
----------------------------------------------
1. Training and serving are different jobs. Training is slow, explores data and needs the whole dataset; serving
   must be fast, small and predictable. Here nothing is trained: a prediction takes milliseconds.
2. The "engine" (class `Coach`) knows nothing about the screen. The "interface" (the input()/print() code below)
   only calls the engine. The same `Coach` can later be wrapped by a FastAPI endpoint or a phone app without changes.
3. The feature code in `Coach.features()` is a copy of `build_X()` from the notebook. It MUST stay identical to
   the training code, otherwise the models would receive inputs different from the ones they learned from.

How to run
----------
  Colab (after running the notebook, or after uploading pacing_coach_models.joblib to the Files panel):
      %run pacing_coach_app.py                  # interactive: it asks you for the data
      %run pacing_coach_app.py --demo           # replays three built-in runners, no typing needed
      %run pacing_coach_app.py --sex F --splits 24:10 48:30 1:13:20 1:44:05      # one-shot, no questions
  Terminal:
      python pacing_coach_app.py

  Use %run (not !python) in Colab: %run lets input() receive what you type and lets plots appear in the notebook.

Not a medical device: it estimates pacing risk from historical race data. It cannot detect medical problems.
"""
from __future__ import annotations

import argparse
import os
import sys
import textwrap
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

KM = 42.195                                   # marathon distance
SEGMENT_PACE_RANGE = (2.4, 15.0)              # min/km; same plausibility rule used to clean the training data
TRAIN_FINISH_RANGE = (120.0, 480.0)           # minutes; finish times the models were trained on
BUNDLE_NAME = "pacing_coach_models.joblib"
LEVEL_NAME = {0: "GREEN", 1: "YELLOW", 2: "RED"}
SAFETY = ("Not a medical device. Pacing advice cannot detect medical problems. If you have severe muscle pain or "
          "weakness, dark urine, chest pain, dizziness or confusion, tell race medical staff or stop and get help "
          "right away.")


# =====================================================================================================
# 1. Small formatting / parsing helpers
# =====================================================================================================
def parse_split(text: str) -> float:
    """'24:30' -> 24.5 (mm:ss);  '1:13:20' -> 73.33 (h:mm:ss). Returns minutes. Raises ValueError if unreadable."""
    parts = str(text).strip().split(":")
    try:
        nums = [float(p) for p in parts]
    except ValueError:
        raise ValueError(f"I cannot read '{text}'. Use mm:ss or h:mm:ss, for example 24:30 or 1:13:20.") from None
    if len(nums) not in (2, 3) or any(n < 0 for n in nums):
        raise ValueError(f"I cannot read '{text}'. Use mm:ss or h:mm:ss, for example 24:30 or 1:13:20.")
    if any(n >= 60 for n in nums[1:]):
        raise ValueError(f"Minutes and seconds must be below 60 in '{text}'.")
    return nums[0] * 60 + nums[1] + nums[2] / 60 if len(nums) == 3 else nums[0] + nums[1] / 60


def fmt_hms(minutes: float) -> str:
    s = int(round(minutes * 60))
    return f"{s // 3600}:{(s % 3600) // 60:02d}:{s % 60:02d}"


def fmt_pace(min_per_km: float, per_mile: bool = False) -> str:
    p = min_per_km * (1.609344 if per_mile else 1.0)
    s = int(round(p * 60))
    return f"{s // 60}:{s % 60:02d}"


def use_color() -> bool:
    if os.environ.get("NO_COLOR"):
        return False
    return sys.stdout.isatty() or "ipykernel" in sys.modules or "google.colab" in sys.modules


_ANSI = {0: "\033[1;32m", 1: "\033[1;33m", 2: "\033[1;31m"}      # green / yellow / red, bold


def tag(level, text, color):
    return f"{_ANSI[level]}{text}\033[0m" if (color and level is not None) else text


# =====================================================================================================
# 2. The engine: loads the trained bundle, produces the assessment and the advice
# =====================================================================================================
class Coach:
    """Everything the app knows how to do, with no input() or print() inside, so it can be reused by an API."""

    def __init__(self, bundle: dict):
        self.names = list(bundle["cp_names"])                 # ['5K', '10K', '15K', 'Half', '25K', '30K', '35K']
        self.km = np.asarray(bundle["cp_km"], dtype=float)
        self.ref = bundle["ref"]                              # median pace by checkpoint and sex (training data only)
        self.q80 = bundle["q80"]                              # 80% interval half-width, relative (validation year)
        self.yellow, self.red = bundle["yellow"], bundle["red"]   # alert thresholds on the risk score (validation year)
        self.reg, self.clf = bundle["reg"], bundle["clf"]     # one fitted model per checkpoint
        self.severe_ratio = bundle["severe_ratio"]            # 1.30: second half >= 1.30 x first half

    # ---- features: IDENTICAL to build_X() in the notebook, for a single runner ----
    def features(self, female: int, elapsed: list[float]) -> pd.DataFrame:
        k = len(elapsed) - 1
        T = np.asarray(elapsed, dtype=float)
        seg_km = np.diff(np.r_[0.0, self.km[:k + 1]])
        P = np.diff(np.r_[0.0, T]) / seg_km                   # pace of each segment so far, min/km
        avg = T[-1] / self.km[k]
        X = {f"pace_seg{j + 1}": P[j] for j in range(k + 1)}
        X["pace_avg"] = avg
        X["female"] = int(female)
        X["rel_pace"] = avg / self.ref[(k, int(female))]      # pace relative to the same-sex median
        if k >= 1:
            X["last_vs_avg"] = P[-1] / avg                    # recent drift
            X["first_vs_rest"] = P[0] / P[1:].mean()          # fast-start indicator
            X["pace_cv"] = P.std() / P.mean()                 # pacing variability
        return pd.DataFrame([X])

    # ---- one assessment at the latest checkpoint ----
    def assess(self, female: int, elapsed: list[float]) -> dict:
        k = len(elapsed) - 1
        X = self.features(female, elapsed)
        rule3 = elapsed[k] * KM / self.km[k]                  # "hold the current pace to the finish"
        pred = float(rule3 * (1.0 + self.reg[k].predict(X)[0]))
        t_prev, d_prev = (elapsed[k - 1], self.km[k - 1]) if k >= 1 else (0.0, 0.0)
        a = {"k": k, "checkpoint": self.names[k], "elapsed": float(elapsed[k]), "pred": pred,
             "lo": pred * (1 - self.q80[k]), "hi": pred * (1 + self.q80[k]), "rule_of_three": float(rule3),
             "last_pace": (elapsed[k] - t_prev) / (self.km[k] - d_prev),
             "expected_pace": (pred - elapsed[k]) / (KM - self.km[k]), "risk": None, "level": None}
        if k in self.clf:
            s = float(self.clf[k].predict_proba(X)[0, 1])
            a["risk"], a["level"] = s, (2 if s >= self.red[k] else 1 if s >= self.yellow[k] else 0)
        return a

    # ---- advice: escalates if the risk persists, never orders the runner to stop ----
    def message(self, a: dict, history: list[dict]) -> tuple[str, str]:
        lvl, cur, exp = a["level"], a["last_pace"], a["expected_pace"]
        if lvl is None:
            return "INFO", ("Settling in: risk estimates start at 10K." if a["k"] == 0 else
                            "Late race: the forecast is shown; slowdown alerts only run from 10K to 30K.")
        exp_up = max(exp / cur - 1.0, 0.0)
        consecutive = 0
        for h in reversed(history):
            if h["level"] in (1, 2):
                consecutive += 1
            else:
                break
        eased = bool(history) and cur >= history[-1]["last_pace"] * 1.05    # slowed >= 5% vs the previous segment
        if lvl == 0:
            return "GREEN", (f"Low estimated risk of a severe slowdown (second half {self.severe_ratio:.2f}x the first "
                             f"half or more). Keep it steady; stay on top of fluids and fuel.")
        ease = max(0.5 * exp_up, 0.03) if lvl == 1 else max(exp_up, 0.10)
        target = cur * (1 + ease)
        tgt = f"{fmt_pace(target)}/km ({fmt_pace(target, True)}/mile)"
        if lvl == 1:
            return "YELLOW", (f"Caution: runners with a profile like yours slowed down sharply later more often than "
                              f"average. Consider easing to about {tgt} for the next 5K.")
        if consecutive >= 1 and eased:
            return "RED", (f"Your pace has slowed since the last checkpoint, but the risk is still high. Keep it "
                           f"controlled: about {tgt} or slower for the next 5K, and we will re-check at the next checkpoint.")
        if consecutive >= 1:
            return "RED", (f"Second high-risk alert and your pace has not eased. Please slow down considerably now, to "
                           f"about {tgt}. A controlled finish is worth far more than the minutes you would save by "
                           f"holding this pace.")
        return "RED", (f"High risk of a severe slowdown. Please slow down now: aim for about {tgt} or slower. "
                       f"A controlled second half beats a crash later.")

    # ---- convenience: assess + advise one new checkpoint, given the history so far ----
    def step(self, female: int, elapsed: list[float], history: list[dict]) -> dict:
        a = self.assess(female, elapsed)
        a["stage"], a["message"] = self.message(a, history)
        return a

    def journey(self, female: int, elapsed_all: list[float]) -> list[dict]:
        hist: list[dict] = []
        for k in range(len(elapsed_all)):
            hist.append(self.step(female, list(elapsed_all[:k + 1]), hist))
        return hist


# =====================================================================================================
# 3. Loading the trained bundle
# =====================================================================================================
def locate_bundle(path: str | None) -> Path:
    if path:                                                  # an explicit path must exist: no silent fallback
        if Path(path).is_file():
            return Path(path)
        raise FileNotFoundError(f"The model file '{path}' does not exist.")
    here = Path(globals().get("__file__", ".")).resolve().parent
    candidates = [Path(BUNDLE_NAME), here / BUNDLE_NAME, Path("/content") / BUNDLE_NAME,
                  Path("/content/drive/MyDrive") / BUNDLE_NAME]
    for c in candidates:
        if c.is_file():
            return c
    raise FileNotFoundError(
        f"I could not find '{BUNDLE_NAME}'.\n"
        "  * Run the notebook first: its last cell creates the file in the same folder as the notebook, or\n"
        "  * upload the file in the Colab 'Files' panel (left sidebar), or\n"
        "  * pass its location:  --model /path/to/pacing_coach_models.joblib")


def load_coach(path: str | None) -> Coach:
    f = locate_bundle(path)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        bundle = joblib.load(f)
    if any("version" in str(w.message).lower() for w in caught):
        print("Note: the models were saved with a different scikit-learn version than the one running now. "
              "If results look odd, re-run the notebook's last cell in this same session to regenerate the file.\n")
    return Coach(bundle)


# =====================================================================================================
# 4. Screen output
# =====================================================================================================
def show_assessment(a: dict, color: bool) -> None:
    risk = "n/a (not estimated at this checkpoint)" if a["risk"] is None else f"{a['risk']:.0%} chance of a severe slowdown"
    print("-" * 100)
    print(f" {a['checkpoint']:>4} | elapsed {fmt_hms(a['elapsed'])} | pace over the last segment "
          f"{fmt_pace(a['last_pace'])}/km ({fmt_pace(a['last_pace'], True)}/mile)")
    print(f"   Forecast finish : {fmt_hms(a['pred'])}   (80% interval {fmt_hms(a['lo'])} to {fmt_hms(a['hi'])})")
    print(f"   If you hold this pace to the end (rule of three): {fmt_hms(a['rule_of_three'])}")
    print(f"   Risk            : {risk}   [{tag(a['level'], a['stage'], color)}]")
    if not TRAIN_FINISH_RANGE[0] <= a["pred"] <= TRAIN_FINISH_RANGE[1]:
        print("   Warning: this forecast is outside the 2:00 to 8:00 finish range the models were trained on.")
    print(textwrap.fill(f"Coach: {a['message']}", 100, initial_indent="   ", subsequent_indent="          "))


def show_closing(hist: list[dict]) -> None:
    print("-" * 100)
    last = hist[-1]
    print(f"Summary: last checkpoint {last['checkpoint']}, forecast finish {fmt_hms(last['pred'])} "
          f"(80% interval {fmt_hms(last['lo'])} to {fmt_hms(last['hi'])}).")
    print()
    print(textwrap.fill(SAFETY, 100))
    print()


def plot_result(coach: Coach, female: int, elapsed: list[float], hist: list[dict], title: str, save_to: str | None) -> None:
    import matplotlib
    import matplotlib.pyplot as plt
    import matplotlib.ticker as mticker
    INK, INK2, GRID, BLUE, ORANGE, GRAY = "#191919", "#666666", "#e8e8e8", "#257de0", "#f47230", "#8a8a8a"
    colors = {0: "#0aac23", 1: "#fbb315", 2: "#dc3c3d"}                 # status colors, always with a letter label
    k = len(elapsed) - 1
    edges = np.r_[0.0, coach.km[:k + 1]]
    mids = edges[:-1] + np.diff(edges) / 2
    P = np.diff(np.r_[0.0, elapsed]) / np.diff(edges)
    pace_fmt = mticker.FuncFormatter(lambda v, _: f"{int(v)}:{int(round((v % 1) * 60)):02d}")
    time_fmt = mticker.FuncFormatter(lambda v, _: f"{int(v // 60)}:{int(round(v % 60)):02d}")
    with plt.rc_context({"axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "axes.grid.axis": "y",
                         "grid.color": GRID, "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2,
                         "ytick.color": INK2, "axes.titlelocation": "left", "axes.titleweight": "bold", "legend.frameon": False}):
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 4.6))
        # left: the pace the runner actually held, the alert at each checkpoint, and the pace expected for the rest
        ax1.plot(mids, P, color=BLUE, lw=2.6, marker="o", ms=5, label="Your pace so far", zorder=2)
        last = hist[-1]
        xr = coach.km[k] + (KM - coach.km[k]) / 2
        ax1.plot([mids[-1], xr], [P[-1], last["expected_pace"]], color=ORANGE, ls="--", lw=2.2, marker="o", ms=6,
                 markevery=[1], label="Pace expected over the rest of the race")
        for a in hist:
            if a["level"] is None:
                continue
            ax1.scatter([mids[a["k"]]], [P[a["k"]]], s=270, color=colors[a["level"]], edgecolor="white", lw=1.5, zorder=3)
            ax1.text(mids[a["k"]], P[a["k"]], LEVEL_NAME[a["level"]][0], ha="center", va="center", fontsize=8.5,
                     fontweight="bold", color=INK, zorder=4)
        ax1.set_xlim(0, KM)
        ax1.yaxis.set_major_formatter(pace_fmt)
        ax1.set_xlabel("Distance (km)"); ax1.set_ylabel("Pace (min/km)")
        ax1.set_title("Pace and alerts (G = green, Y = yellow, R = red)")
        ax1.legend(loc="upper left", fontsize=8.5)
        # right: how the finish-time forecast evolved, with its 80% interval
        xs = coach.km[:k + 1]
        ax2.fill_between(xs, [a["lo"] for a in hist], [a["hi"] for a in hist], color=BLUE, alpha=0.18, lw=0, label="80% interval")
        ax2.plot(xs, [a["pred"] for a in hist], color=BLUE, lw=2.6, marker="o", ms=5, label="Forecast finish")
        ax2.plot(xs, [a["rule_of_three"] for a in hist], color=GRAY, ls="--", lw=1.8, label="Rule of three (constant pace)")
        ax2.set_xlim(0, KM)
        ax2.yaxis.set_major_formatter(time_fmt)
        ax2.set_xlabel("Checkpoint (km)"); ax2.set_ylabel("Predicted finish (h:mm)")
        ax2.set_title("Finish-time forecast at each checkpoint")
        ax2.legend(loc="best", fontsize=8.5)
        fig.suptitle(title, x=0.01, ha="left", fontsize=12.5, fontweight="bold", color=INK)
        fig.text(0.01, -0.02, "Not a medical device. Estimates come from historical race data (Berlin 1999 to 2019).",
                 fontsize=8.5, color=INK2)
        fig.tight_layout()
        if save_to:
            fig.savefig(save_to, dpi=150, bbox_inches="tight")
            print(f"(Chart saved as {save_to})")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            plt.show()
        plt.close(fig)


# =====================================================================================================
# 5. Running the coach: one-shot, demo and interactive modes
# =====================================================================================================
def run_runner(coach: Coach, female: int, elapsed: list[float], color: bool, plot: bool, title: str, save_to: str | None) -> None:
    """Non-interactive replay: print the advice at every checkpoint, then the summary and the chart."""
    hist = coach.journey(female, elapsed)
    for a in hist:
        show_assessment(a, color)
    show_closing(hist)
    if plot:
        plot_result(coach, female, elapsed, hist, title, save_to)


def paces_to_splits(coach: Coach, paces: list[float]) -> list[float]:
    """Segment paces (min/km) -> cumulative minutes at each checkpoint (used by the built-in demo runners).
    Rounded to whole seconds, exactly what a person would type from a watch."""
    cum = np.cumsum(np.array(paces) * np.diff(np.r_[0.0, coach.km]))
    return [round(v * 60) / 60 for v in cum]


DEMO_RUNNERS = {
    "Demo 1: even pacing (male)":                         [4.83, 4.83, 4.83, 4.85, 4.88, 4.90, 4.93],
    "Demo 2: fast start, then fading steadily (male)":     [4.50, 4.60, 4.80, 5.10, 5.60, 6.20, 6.80],
    "Demo 3: slow, persistent fade (male)":               [4.40, 4.50, 4.75, 5.00, 5.20, 5.40, 5.60],
}


def run_demo(coach: Coach, color: bool, plot: bool) -> None:
    for i, (title, paces) in enumerate(DEMO_RUNNERS.items(), 1):
        elapsed = paces_to_splits(coach, paces)
        print("=" * 100)
        print(f"{title}\nsplits entered: {[fmt_hms(v) for v in elapsed]}")
        run_runner(coach, 0, elapsed, color, plot, title, f"pacing_coach_demo{i}.png")


def ask(prompt: str) -> str | None:
    try:
        return input(prompt).strip()
    except EOFError:
        return None


def interactive(coach: Coach, color: bool, plot: bool) -> None:
    print("=" * 100)
    print(" PACING RISK COACH")
    print("=" * 100)
    print(textwrap.fill(
        "Enter your CUMULATIVE time (the clock time since the start, not the time of each segment) at each checkpoint "
        "as you pass it, in mm:ss or h:mm:ss. After every entry the coach gives a forecast, a risk level and advice. "
        "Press Enter on an empty line when you have no more checkpoints, or type q to quit.", 100))
    print()
    while True:
        # --- sex ---
        female = None
        while female is None:
            s = ask("Sex (M/F): ")
            if s is None or s.lower() == "q":
                return
            if s.lower().startswith(("f", "w")):
                female = 1
            elif s.lower().startswith("m"):
                female = 0
            else:
                print("  Please type M or F.")
        # --- checkpoints, one at a time ---
        elapsed: list[float] = []
        hist: list[dict] = []
        for k, name in enumerate(coach.names):
            label = "the HALF MARATHON (21.1 km)" if name == "Half" else name
            while True:
                raw = ask(f"Cumulative time at {label}  (Enter = finish): ")
                if raw is None or raw.lower() == "q":
                    return
                if raw == "":
                    break
                try:
                    t = parse_split(raw)
                    prev_t, prev_d = (elapsed[-1], coach.km[k - 1]) if elapsed else (0.0, 0.0)
                    if t <= prev_t:
                        raise ValueError(f"This time must be larger than the previous one ({fmt_hms(prev_t)}).")
                    pace = (t - prev_t) / (coach.km[k] - prev_d)
                    if not SEGMENT_PACE_RANGE[0] <= pace <= SEGMENT_PACE_RANGE[1]:
                        raise ValueError(f"That implies {fmt_pace(pace)}/km over the last segment, which is outside the "
                                         f"{SEGMENT_PACE_RANGE[0]}-{SEGMENT_PACE_RANGE[1]} min/km range the models "
                                         f"were trained on. Please check the time.")
                except ValueError as e:
                    print(f"  {e}")
                    continue
                elapsed.append(t)
                a = coach.step(female, elapsed, hist)
                hist.append(a)
                show_assessment(a, color)
                break
            if raw == "":
                break
        if hist:
            show_closing(hist)
            if plot:
                plot_result(coach, female, elapsed, hist, "Pacing Risk Coach: your race so far", "pacing_coach_result.png")
        else:
            print("No times entered.\n")
        again = ask("Another runner? (y/N): ")
        if again is None or not again.lower().startswith("y"):
            print("Goodbye.")
            return
        print()


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Pacing Risk Coach: forecast, risk level and advice from race splits.")
    ap.add_argument("--model", help=f"path to {BUNDLE_NAME} (default: the current folder, the script folder or /content)")
    ap.add_argument("--demo", action="store_true", help="replay three built-in runners (no typing needed)")
    ap.add_argument("--sex", choices=["M", "F", "m", "f"], help="one-shot mode: runner's sex")
    ap.add_argument("--splits", nargs="+", metavar="TIME", help="one-shot mode: cumulative times at 5K 10K 15K Half 25K 30K 35K, in order")
    ap.add_argument("--no-plot", action="store_true", help="do not draw the chart")
    ap.add_argument("--no-color", action="store_true", help="plain text output")
    args, _ = ap.parse_known_args(argv)          # parse_known_args: ignores extra arguments Jupyter/Colab may add
    color = use_color() and not args.no_color
    plot = not args.no_plot

    try:
        coach = load_coach(args.model)
    except FileNotFoundError as e:
        print(e)
        return

    if args.demo:
        run_demo(coach, color, plot)
    elif args.splits:
        if not args.sex:
            print("One-shot mode needs --sex M or --sex F.")
            return
        try:
            elapsed = [parse_split(t) for t in args.splits]
        except ValueError as e:
            print(e)
            return
        if len(elapsed) > len(coach.names) or any(b <= a for a, b in zip(elapsed, elapsed[1:])):
            print(f"Give between 1 and {len(coach.names)} increasing cumulative times (checkpoints: {', '.join(coach.names)}).")
            return
        run_runner(coach, 1 if args.sex.lower() == "f" else 0, elapsed, color, plot, "Pacing Risk Coach", "pacing_coach_result.png")
    else:
        interactive(coach, color, plot)


if __name__ == "__main__":
    main()
