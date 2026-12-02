// GPU で細胞を並べて回すとき、刻みと刻みの間は膜電位と状態変数を VRAM に置いておく必要があり、細胞が増えると VRAM から溢れる。
// スライドに縮めて置くので、文字は本文の図より大きく、状態の箱は一部を … で省く。
#import "@preview/fletcher:0.5.8" as fletcher: diagram, edge, node
#import "../parts/style.typ": style
#show: style
#set text(size: 16pt)

#let red = rgb("#d62728")

// 1 細胞が持ち越す状態（膜電位、ゲート、Ca 濃度）。途中は … で省く。
#let states = ($V$, $m$, $h$, $n$, $dots$, $chi$)

// 1 細胞の状態の並び。overflow なら VRAM に入りきらない行として赤い破線で描く。
#let row(label, overflow: false) = {
  let color = if overflow { red } else { black }
  let dash = if overflow { "dashed" } else { none }
  stack(
    dir: ltr,
    spacing: 2mm,
    box(width: 32mm, align(right + horizon, text(fill: color, label))),
    ..states.map(x => box(
      width: 9mm,
      height: 9mm,
      stroke: (paint: color, thickness: 0.8pt, dash: dash),
      align(center + horizon, text(fill: color, x)),
    )),
  )
}

// GPU の計算コア。1 つが 1 区画を受け持つ。
#let cores = grid(
  columns: 3,
  gutter: 2mm,
  ..range(9).map(_ => box(
    width: 9mm,
    height: 9mm,
    fill: luma(225),
    stroke: 0.6pt,
  )),
)

#let memory = stack(
  spacing: 2mm,
  row[細胞 1],
  row[細胞 2],
  align(center, $dots.v$),
  row[細胞 $N$],
)

#diagram(
  spacing: (18mm, 6mm),
  edge-stroke: 1pt,
  node(
    (0, 0),
    stack(spacing: 3mm, align(center)[GPU], cores),
    name: <gpu>,
    shape: rect,
    stroke: 1pt,
    inset: 4mm,
  ),
  node(
    (1, 0),
    stack(spacing: 3mm, align(center)[VRAM], memory),
    name: <vram>,
    shape: rect,
    stroke: 1pt,
    inset: 4mm,
  ),
  node((1, 1), stack(spacing: 2mm, row(overflow: true)[細胞 $N+1$], align(
    center,
    text(fill: red)[入りきらない],
  ))),
  edge(<vram>, <gpu>, "-|>", bend: -30deg, label: [時刻 $t$ の状態], label-side: right),
  edge(<gpu>, <vram>, "-|>", bend: -30deg, label: [時刻 $t + Delta t$ の状態], label-side: right),
  node((0, 1), [1 刻みごとに \ 全細胞を読み書き]),
)
