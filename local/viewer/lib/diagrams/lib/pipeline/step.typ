// ④ 圧縮した z(t) から 1 ステップ進める。dz/dt は SINDy、ゲートは AE の decoder で戻し、dv/dt は元の等価回路のまま。
#import "@preview/fletcher:0.5.8" as fletcher: diagram, edge, node
#import "../parts/style.typ": style
#show: style

#let block(pos, body, name, ..args) = node(
  pos,
  body,
  name: name,
  stroke: 1pt,
  inset: 6pt,
  shape: rect,
  ..args,
)
#let dot(pos) = node(
  pos,
  none,
  shape: circle,
  radius: 1.5pt,
  fill: black,
  stroke: none,
)

#diagram(
  spacing: (8mm, 6mm),
  edge-stroke: 0.8pt,
  node((0, 0), [$z_1 (t)$ \ $dots.v$ \ $z_5 (t)$], name: <zin>),
  node((0, 2), $v(t)$, name: <vin>),
  node((3, -0.55), text(fill: red)[identified by SINDy]),
  block((3, 0), $display((d z) / (d t))$, <dz>),
  block(
    (3, 3),
    [AE \ #text(size: 8pt)[decoder]],
    <dec>,
    shape: fletcher.shapes.trapezium.with(dir: left, angle: 25deg),
    height: 14mm,
  ),
  block((5, 2), $display((d v) / (d t))$, <dv>),
  block(
    (7, 1),
    [ODE solver \ #text(size: 8pt)[Euler, $Delta t = 0.1 "ms"$]],
    <ode>,
    enclose: ((7, 0), (7, 2)),
  ),
  node(
    (8, 0),
    [$z_1 (t + Delta t)$ \ $dots.v$ \ $z_5 (t + Delta t)$],
    name: <zout>,
  ),
  node((8, 2), $v(t + Delta t)$, name: <vout>),

  edge(<zin>, <dz>, "-|>"),
  dot((1, 0)),
  edge((1, 0), (1, 3), <dec>, "-|>"),
  edge(<vin>, <dv>, "-|>", crossing: true),
  dot((3, 2)),
  edge((3, 2), <dz>, "-|>"),
  edge(
    <dec>,
    (5, 3),
    <dv>,
    "-|>",
    label: $m(t), n(t), dots$,
    label-side: right,
    label-pos: 0.3,
  ),
  edge(<dz>, (7, 0), "-|>", snap-to: (auto, <ode>)),
  edge(<dv>, (7, 2), "-|>", snap-to: (auto, <ode>)),
  edge((7, 0), <zout>, "-|>", snap-to: (<ode>, auto)),
  edge((7, 2), <vout>, "-|>", snap-to: (<ode>, auto)),
)
