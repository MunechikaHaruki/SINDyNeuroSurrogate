// ③ 膜電位と潜在変数から、潜在変数の時間微分を SINDy で同定する。
#import "@preview/fletcher:0.5.8" as fletcher: diagram, edge, node
#import "../parts/style.typ": style
#import "../parts/signals.typ": *
#show: style

#diagram(
  spacing: (10mm, 4mm),
  edge-stroke: 0.8pt,
  node((0, -1), text(fill: blue, $v(t)$), name: <v>),
  node((0, 1), text(fill: green, $z(t)$), name: <z>),
  node(
    (1, 0),
    [SINDy \ #text(fill: red, size: 9pt)[rate based basis]],
    name: <sindy>,
    stroke: 1pt,
    inset: 8pt,
  ),
  edge(<v>, <sindy>, "-|>", stroke: 0.8pt + blue),
  edge(<z>, <sindy>, "-|>", stroke: 0.8pt + green),
  edge(<sindy>, <dz>, "-|>"),
  node(
    (2, 0),
    $display((d z_1) / (d t)), dots, display((d z_5) / (d t))$,
    name: <dz>,
  ),
)
