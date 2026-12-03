// 代理モデルの学習の流れ（スライド用）。上の段に教師データ（19 区画の soma に学習電流を入れたときの soma の h, n, c と V）を隣り合わせに置き、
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

// 教師データ：まとめる 3 つのゲート（左）と膜電位（右）
#let gates = grid(
  columns: 2,
  column-gutter: 2mm,
  row-gutter: 2mm,
  align: horizon,
  smooth(freq: 1.4, phase: 0.6, w: 30mm, stroke: 1pt + blue),
  text(fill: blue, $h(t)$),

  smooth(freq: 1.9, phase: 2.2, w: 30mm, stroke: 1pt + blue),
  text(fill: blue, $n(t)$),

  smooth(freq: 1.1, phase: 4.0, w: 30mm, stroke: 1pt + blue),
  text(fill: blue, $c(t)$),
)
#let voltage = grid(
  columns: 2,
  column-gutter: 2mm,
  align: horizon,
  spikes((0.2, 0.45, 0.72), w: 30mm, h: 7mm, stroke: 1pt + black), $V(t)$,
)

// 上段の見出し。列の幅を広げないように図の外に置く
#align(center, text(size: 12pt)[
  教師データ：元のモデルに学習電流を入れた軌道 \
  #text(size: 11pt)[学習電流：9000 ms、20 ms ごとに振幅を ${-5, 1.3, 6.3, 20}$ μA/cm² から選ぶステップ電流]
])
#v(-2mm)
#diagram(
  spacing: (12mm, 14mm),
  edge-stroke: 1pt,
  // 上段：教師データ。ゲートと膜電位を隣に並べる
  node((0.55, 0), gates, name: <gates>),
  node((1.5, 0), voltage, name: <volt>),
  // 下段：まとめて、式を同定する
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
  node(
    (2, 1.72),
    stack(
      spacing: 2mm,
      text(
        fill: red,
        size: 13pt,
      )[教師データの $d z \/ d t$ に合うように、\ 係数 $xi_k$ を最小二乗で決める],
      text(
        size: 13pt,
      )[$theta_k in {alpha_x (V), thin alpha_x (V) z, thin beta_x (V), thin beta_x (V) z mid(|) x in {#hnc}}$],
    ),
  ),
  // ゲートは左下の PCA へ、膜電位は右下の SINDy へ
  edge(<gates>, (0.55, 0.55), (0, 0.55), <pca>, "-|>"),
  edge(<volt>, (1.5, 0.55), (2, 0.55), <sindy>, "-|>"),
  edge(<pca>, <z>, "-|>"),
  edge(<z>, <sindy>, "-|>"),
)
