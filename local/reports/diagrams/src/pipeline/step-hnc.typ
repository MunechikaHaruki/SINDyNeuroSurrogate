// 代理モデルの 1 刻み（スライド用）。色は 黒＝Traub の式のまま、青＝圧縮するゲート h, n, c とまとめた z、赤＝学習するモデル（SINDy と PCA）。h, n, c を PCA で 1 本の z にまとめ、dz/dt は SINDy（ODE そのものを学習）、h, n, c は PCA の逆向き（復元）で戻す。
// V と残りの状態 x は Traub の式のまま。step.typ（NEURO2026 の AE 版）を、今の h+n+c・PCA の形に直したもの。
#import "@preview/fletcher:0.5.8" as fletcher: diagram, edge, node
#import "../parts/style.typ": style
#show: style
#set text(size: 28pt)

#let red = rgb("#d62728")
#let blue = rgb("#3333b3")
// 圧縮するゲート h, n, c（青。z と同じ色で、まとめる前と後をつなぐ）
#let hnc = text(fill: blue, $h, n, c$)

#let block(pos, body, name, ..args) = node(
  pos,
  pad(y: 5pt, body),
  name: name,
  stroke: 1pt,
  inset: 7pt,
  shape: rect,
  ..args,
)
#let dot(pos) = node(
  pos,
  none,
  shape: circle,
  radius: 2pt,
  fill: black,
  stroke: none,
)

#align(center, stack(
  spacing: 8mm,
  diagram(
  spacing: (6mm, 4mm),
  edge-stroke: 1pt,
  node((0, 0), text(fill: blue, $z(t)$), name: <zin>),
  node((0, 2), $V(t)$, name: <vin>),
  node(
    (0, 4),
    [$x(t)$ \ #text(size: 24pt)[残りの状態 \ $m, a, b, dots$]],
    name: <xin>,
  ),

  node((5, 0.95), text(fill: red, size: 24pt)[ODE そのものを学習（SINDy）]),
  block(
    (5, 0),
    $display((d z) / (d t) = sum_k xi_k thin theta_k (V, z))$,
    <dz>,
    stroke: 1pt + red,
  ),
  block(
    (3, 3),
    [復元（PCA） \ #text(size: 24pt)[$z -> #hnc$]],
    <dec>,
    stroke: 1pt + red,
    shape: fletcher.shapes.trapezium.with(dir: left, angle: 25deg),
    inset: 8pt,
  ),
  block((5, 2), $display(C (d V) / (d t) = -I_"ion" (V, #hnc, x) + I_"inj")$, <dv>),
  block((5, 4), $display((d x) / (d t) = alpha_x (V)(1 - x) - beta_x (V) x)$, <dx>),
  block(
    (7, 2),
    [前進 Euler \ #text(size: 24pt)[$Delta t = 0.01 "ms"$]],
    <ode>,
    enclose: ((7, 0), (7, 4)),
  ),
  node((8.5, 0), text(fill: blue, $z(t + Delta t)$), name: <zout>),
  node((8.5, 2), $V(t + Delta t)$, name: <vout>),
  node((8.5, 4), $x(t + Delta t)$, name: <xout>),

  edge(<zin>, <dz>, "-|>"),
  dot((1, 0)),
  edge((1, 0), (1, 3), <dec>, "-|>"),
  edge(<vin>, <dv>, "-|>", crossing: true, crossing-thickness: 16),
  dot((4, 2)),
  edge((4, 2), (4, 0.3), (5, 0.3), "-|>", snap-to: (none, <dz>)),
  edge(
    <dec>,
    (5, 3),
    <dv>,
    "-|>",
    label: hnc,
    label-side: right,
    label-pos: 0.3,
  ),
  edge(<xin>, <dx>, "-|>"),
  edge(<dx>, <dv>, "-|>"),
  edge(<dz>, (7, 0), "-|>", snap-to: (auto, <ode>)),
  edge(<dv>, (7, 2), "-|>", snap-to: (auto, <ode>)),
  edge(<dx>, (7, 4), "-|>", snap-to: (auto, <ode>)),
  edge((7, 0), <zout>, "-|>", snap-to: (<ode>, auto)),
  edge((7, 2), <vout>, "-|>", snap-to: (<ode>, auto)),
  edge((7, 4), <xout>, "-|>", snap-to: (<ode>, auto)),
  ),
  text(size: 28pt)[黒：Traub の式のまま　#text(fill: blue)[青：圧縮するゲート $h, n, c$ と、まとめた $z$]　#text(fill: red)[赤：学習するモデル]],
))
