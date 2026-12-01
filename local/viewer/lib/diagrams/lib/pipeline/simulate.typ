// ① 多区画モデルの soma に電流を入れてシミュレーションし、区画の膜電位とゲートの時系列を集める。
#import "@preview/fletcher:0.5.8" as fletcher: diagram, edge, node
#import "../parts/style.typ": style
#import "../parts/signals.typ": *
#show: style

#let cell(x, name: none, soma: false) = node(
  (x, 0),
  none,
  name: name,
  width: 7mm,
  height: 5mm,
  stroke: if soma { 1.6pt } else { 0.8pt },
  fill: if soma { blue.lighten(80%) } else { none },
)

#let traces = grid(
  columns: 3,
  column-gutter: 2mm,
  row-gutter: 2mm,
  align: horizon,
  spikes((0.2, 0.45, 0.72)), text(fill: blue, $v(t)$), [],
  smooth(freq: 1.4, phase: 0.6),
  $m(t)$,
  grid.cell(rowspan: 3, stack(
    dir: ltr,
    spacing: 1mm,
    $stretch(\}, size: #18mm)$,
    [6 gates],
  )),
  smooth(freq: 1.9, phase: 2.2), $n(t)$,
  smooth(freq: 1.1, phase: 4.0), $h(t)$,
  align(center, $dots.v$), [], [],
)

#diagram(
  spacing: (1.5mm, 6mm),
  edge-stroke: 0.8pt,
  ..range(7).map(i => cell(i, name: label("c" + str(i)), soma: i == 3)),
  ..range(6).map(i => edge(label("c" + str(i)), label("c" + str(i + 1)))),
  node(
    (3, -1),
    overhang(stack(dir: ltr, spacing: 2mm, $I_"ext"$, pulses((
      0,
      0.7,
      0.2,
      1.0,
      0.1,
      0.55,
      0.9,
      0.15,
      0.6,
      0,
    )))),
    name: <iext>,
    inset: 0pt,
  ),
  edge(<iext>, <c3>, "-|>"),
  node((1, 1), overhang([soma]), name: <soma>, inset: 0pt),
  edge(<soma>, <c3>, "-"),
  edge(
    <c3>,
    (3, 2),
    <traces>,
    "-|>",
    label: [record],
    label-side: right,
    label-pos: 0.8,
  ),
  node((7, 2), traces, name: <traces>),
)
