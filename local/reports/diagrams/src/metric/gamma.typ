// 一致率 Γ の数え方（スライド用）。元のモデルの発火ごとに ±2 ms の窓を置き、代理モデルの発火が窓に入れば一致として数える。
// 一致の数から偶然の一致の数を引き、発火の数で正規化したものが Γ（Kistler et al. 1997）。発火の時刻は模式で、実際の値ではない。
#import "../parts/style.typ": style
#show: style
#set text(size: 16pt)

#let width = 110mm
#let row = 10mm
#let window = 4mm
#let blue = rgb("#3333b3")
#let red = rgb("#d62728")
#let green = rgb("#2e8b3a")

// 元のモデルの発火と、代理モデルの発火（0〜1 の時刻）。最後の 1 本は窓から外れ、途中に余計な発火が 1 本ある。
#let original = (0.08, 0.27, 0.46, 0.66, 0.88)
#let model = (0.09, 0.26, 0.36, 0.47, 0.67, 0.95)
#let matched(t) = original.any(o => calc.abs(o - t) * width < window / 2)

#let spike(x, color) = place(dx: x * width - 1.25pt, dy: 1.5mm, box(width: 2.5pt, height: row - 3mm, fill: color))

#grid(
  columns: 2,
  column-gutter: 4mm,
  row-gutter: 2mm,
  align: (right + horizon, left + horizon),
  [元のモデル],
  box(width: width, height: row, {
    for o in original {
      place(dx: o * width - window / 2, box(width: window, height: row, fill: green.lighten(75%)))
      spike(o, black)
    }
  }),
  [代理モデル],
  box(width: width, height: row, {
    for o in original { place(dx: o * width - window / 2, box(width: window, height: row, fill: green.lighten(75%))) }
    for m in model { spike(m, if matched(m) { blue } else { red }) }
  }),
  [],
  text(size: 13pt)[#box(width: 4mm, height: 3mm, fill: green.lighten(75%)) ±2 ms の窓　#text(fill: blue)[| 一致]　#text(fill: red)[| 外れ]],
)
