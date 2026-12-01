// ② ゲートだけを AE の encoder で潜在変数へ圧縮する。
#import "@preview/fletcher:0.5.8" as fletcher: diagram, edge, node
#import "../parts/style.typ": style
#import "../parts/signals.typ": *
#show: style

#let gates = stack(
  spacing: 2mm,
  smooth(freq: 1.4, phase: 0.6),
  smooth(freq: 1.9, phase: 2.2),
  smooth(freq: 1.1, phase: 4.0),
  align(center, $dots.v$),
)
#let latents = stack(
  spacing: 2mm,
  stack(
    dir: ltr,
    spacing: 2mm,
    smooth(freq: 1.2, phase: 1.0, w: 16mm, stroke: 1pt + green),
    text(fill: green, $z_1 (t)$),
  ),
  stack(
    dir: ltr,
    spacing: 2mm,
    smooth(freq: 0.9, phase: 3.4, w: 16mm, stroke: 1pt + green),
    text(fill: green, $z_2 (t)$),
  ),
  align(center, $dots.v$),
  [5 latent variables],
)

#diagram(
  spacing: 8mm,
  edge-stroke: 0.8pt,
  node(
    (0, 0),
    stack(dir: ltr, spacing: 1mm, gates, $stretch(\}, size: #24mm)$, [6 gates]),
    name: <gates>,
  ),
  edge(<gates>, <enc>, "-|>"),
  node(
    (1, 0),
    [AE \ #text(size: 8pt)[encoder]],
    name: <enc>,
    shape: fletcher.shapes.trapezium.with(dir: right, angle: 25deg),
    stroke: 1pt,
    height: 18mm,
  ),
  edge(<enc>, <z>, "-|>"),
  node((2, 0), latents, name: <z>),
)
