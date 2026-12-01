# /// script
# dependencies = ["schemdraw==0.23", "matplotlib==3.11.2"]
# ///
"""Traub の多区画モデルの 1 区画の等価回路。`uv run traub.py <出力先>` で SVG と PDF を書き出す。"""

import os
import sys
from pathlib import Path

import matplotlib
import schemdraw
import schemdraw.elements as elm

# 描き直しで差分が出ないよう、SVG の日付と id を固定する。
os.environ["SOURCE_DATE_EPOCH"] = "0"
matplotlib.rcParams.update(
    {
        "svg.fonttype": "path",
        "svg.hashsalt": "traub-circuit",
        "mathtext.fontset": "cm",
    }
)
schemdraw.use("matplotlib")

TOP, MID, BOT = 6, 3.5, 0  # 膜の内側の線、抵抗と電池の境、外側の線
AXIAL = 8.5  # 隣の区画とつなぐ線
X_C, X_L, X_NA, X_K, X_END = 0, 3, 6, 9, 10.5


def draw() -> schemdraw.Drawing:
    d = schemdraw.Drawing(show=False)
    d += elm.Line().at((X_C, TOP)).to((X_END, TOP))
    d += elm.Line().at((X_C, BOT)).to((X_END, BOT))
    d += elm.Label().at((X_END + 0.5, TOP)).label(r"$\cdots$")
    d += elm.Label().at((X_END + 0.5, BOT)).label(r"$\cdots$")

    # 膜容量と、イオンごとの抵抗と電池。電池の長い極（＋）は逆転電位の符号の側へ向ける。
    d += elm.Capacitor().at((X_C, TOP)).to((X_C, BOT)).label(r"$C_m$", loc="bottom")
    d += (
        elm.Resistor()
        .at((X_L, TOP))
        .to((X_L, MID))
        .label(r"$\bar{g}_{\mathrm{L}}$", loc="bottom")
    )
    d += (
        elm.BatteryCell()
        .at((X_L, BOT))
        .to((X_L, MID))
        .label(r"$E_{\mathrm{L}}$", loc="bottom")
    )
    d += (
        elm.ResistorVar()
        .at((X_NA, TOP))
        .to((X_NA, MID))
        .label(r"$\bar{g}_{\mathrm{Na}}\, m^2 h$", loc="bottom")
    )
    d += (
        elm.BatteryCell()
        .at((X_NA, MID))
        .to((X_NA, BOT))
        .label(r"$E_{\mathrm{Na}}$", loc="bottom")
    )
    d += (
        elm.ResistorVar()
        .at((X_K, TOP))
        .to((X_K, MID))
        .label(r"$\bar{g}_{\mathrm{K(DR)}}\, n$", loc="bottom")
    )
    d += (
        elm.BatteryCell()
        .at((X_K, BOT))
        .to((X_K, MID))
        .label(r"$E_{\mathrm{K}}$", loc="bottom")
    )

    # 隣の区画との軸方向の結合と、外から入れる電流。
    d += elm.Line().at((X_NA, TOP)).to((X_NA, AXIAL))
    d += elm.Dot().at((X_NA, AXIAL))
    d += elm.Resistor().at((X_NA - 4.5, AXIAL)).to((X_NA, AXIAL)).label(r"$g_{i-1,i}$")
    d += elm.Resistor().at((X_NA, AXIAL)).to((X_NA + 4.5, AXIAL)).label(r"$g_{i,i+1}$")
    d += (
        elm.Dot(open=True)
        .at((X_NA - 4.5, AXIAL))
        .label(r"$\mathrm{Comp}_{i-1}$", loc="left")
    )
    d += (
        elm.Dot(open=True)
        .at((X_NA + 4.5, AXIAL))
        .label(r"$\mathrm{Comp}_{i+1}$", loc="right")
    )
    d += (
        elm.Line(arrow="->")
        .at((X_NA, AXIAL + 1.2))
        .to((X_NA, AXIAL))
        .label(r"$I_{\mathrm{ext}}$", loc="top")
    )
    d += elm.Label().at((X_NA + 1.6, TOP + 0.4)).label(r"$\mathrm{intracellular}$")

    # 外側の線を接地する。
    d += elm.Line().at((X_NA, BOT)).to((X_NA, BOT - 1.2))
    d += elm.Ground().at((X_NA, BOT - 1.2))
    d += elm.Label().at((X_NA + 1.7, BOT - 1.4)).label(r"$\mathrm{extracellular}$")

    # 区画の膜電位は、内側と外側の線の電位差。
    d += (
        elm.Line(arrow="<->")
        .at((X_C - 2, TOP))
        .to((X_C - 2, BOT))
        .label(r"$v_i$", loc="top")
    )
    return d


if __name__ == "__main__":
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("svg", "pdf"):
        draw().save(str(out / f"traub.{ext}"), transparent=True)
