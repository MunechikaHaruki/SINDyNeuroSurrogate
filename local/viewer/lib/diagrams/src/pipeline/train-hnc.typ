// 代理モデルの学習の流れ（スライド用）。上の段で 19 区画の soma に学習電流を入れて soma の V と h, n, c の時系列を集め、
// 下の段で h, n, c を PCA で 1 本の z にまとめ、z の時間微分を SINDy で同定する。simulate.typ・compress.typ・identify.typ（NEURO2026 の AE 版）を今の形に直したもの。色は step-hnc.typ と同じ（黒＝Traub の式のまま、青＝圧縮するゲート h, n, c とまとめた z、赤＝学習するモデル）。
#import "@preview/fletcher:0.5.8" as fletcher: diagram, edge, node
#import "../parts/style.typ": style
#import "../parts/signals.typ": *
#show: style
#set text(size: 16pt)

#let red = rgb("#d62728")
#let hnc = text(fill: blue, $h, n, c$)

#let block(pos, body, name, ..args) = node(
  pos,
  body,
  name: name,
  stroke: 1pt,
  inset: 8pt,
  shape: rect,
  ..args,
)

// 集めた時系列：膜電位と、まとめる 3 つのゲート
#let traces = grid(
  columns: 2,
  column-gutter: 2mm,
  row-gutter: 2mm,
  align: horizon,
  spikes((0.2, 0.45, 0.72), w: 30mm, h: 7mm, stroke: 1pt + black), $V(t)$,
  smooth(freq: 1.4, phase: 0.6, w: 30mm, stroke: 1pt + blue), text(fill: blue, $h(t)$),
  smooth(freq: 1.9, phase: 2.2, w: 30mm, stroke: 1pt + blue), text(fill: blue, $n(t)$),
  smooth(freq: 1.1, phase: 4.0, w: 30mm, stroke: 1pt + blue), text(fill: blue, $c(t)$),
)

#diagram(
  spacing: (12mm, 14mm),
  edge-stroke: 1pt,
  // 上の段：学習データを作る
  node(
    (0, 0),
    stack(spacing: 2mm, [学習電流], pulses(
      (0, 0.7, 0.2, 1.0, 0.1, 0.55, 0.9, 0.15),
      w: 34mm,
      stroke: 1pt + black,
    )),
    name: <iext>,
  ),
  block((1, 0), [Traub 19 区画 \ #text(size: 12pt)[soma に注入]], <traub>),
  node(
    (2, 0),
    stack(spacing: 2mm, text(size: 12pt)[soma の軌道], traces),
    name: <traces>,
  ),
  edge(<iext>, <traub>, "-|>"),
  edge(<traub>, <traces>, "-|>"),
  // 下の段：まとめて、式を同定する
  block(
    (0, 1),
    [PCA \ #text(size: 12pt)[#hnc $->$ #text(fill: blue, $z$)]],
    <pca>,
    stroke: 1pt + red,
    shape: fletcher.shapes.trapezium.with(dir: right, angle: 20deg),
  ),
  node(
    (1, 1),
    stack(
      spacing: 2mm,
      smooth(freq: 1.2, phase: 1.0, w: 30mm, stroke: 1pt + blue),
      text(fill: blue, $z(t)$),
    ),
    name: <z>,
  ),
  block(
    (2, 1),
    [SINDy \ #text(size: 13pt)[$display((d z) / (d t) = sum_k xi_k thin theta_k (V, z))$]],
    <sindy>,
    stroke: 1pt + red,
  ),
  // soma の軌道から下ろし、h, n, c は左の PCA へ、V はそのまま下の SINDy へ分ける
  edge((2, 0.36), (2, 0.5), "-"),
  node((2, 0.5), none, shape: circle, radius: 2pt, fill: black, stroke: none),
  edge((2, 0.5), (0, 0.5), <pca>, "-|>", label: hnc, label-side: right, label-pos: 0.3),
  edge((2, 0.5), <sindy>, "-|>", label: $V$, label-side: left),
  edge(<pca>, <z>, "-|>"),
  edge(<z>, <sindy>, "-|>"),
)
