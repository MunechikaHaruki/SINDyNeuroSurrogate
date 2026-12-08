// 区画の図の部品。図は区画の並びをデータで書き、ここの関数に描かせる。
#import "@preview/fletcher:0.5.8" as fletcher: diagram, edge, node

// 区画の図の既定の間隔と線の太さで diagram を描く。
#let compartments(..args) = diagram(spacing: 10mm, edge-stroke: 0.8pt, ..args)

// 区画の型ごとの表示名。
#let kinds = (
  hh: [HH],
  hh2: [HH$'$],
  passive: [passive],
  surr: [surrogate],
)

// 区画を一つ置く。kind は kinds の鍵か、そのまま表示する内容。
#let comp(pos, name, kind) = node(
  pos,
  if type(kind) == str { kinds.at(kind) } else { kind },
  name: label(name),
  shape: rect,
  width: 20mm,
  height: 11mm,
  stroke: 0.8pt,
)

// 区画どうしの双方向の結合。
#let couple(a, b, ..args) = edge(label(a), label(b), "<|-|>", ..args)

// 区画の上辺を通る電流の矢印とその名前。dx は中心からの横のずれ、into が true なら区画へ入る向き。..membrane(...) で渡す。
#let membrane(name, current, dx: 0mm, into: false, len: 7mm) = {
  let at = str(name) + ".north"
  let near = (rel: (dx, 0mm), to: at)
  let far = (rel: (dx, len), to: at)
  let (from, to) = if into { (far, near) } else { (near, far) }
  (
    edge(from, to, "-|>", snap-to: (none, none)),
    node((rel: (dx, len + 2.5mm), to: at), current, stroke: none, inset: 0pt),
  )
}

// 区画を横一列に並べ、隣どうしを結合する。名前は "<prefix><番号>" になる。diagram へは ..chain(...) で渡す。
#let chain(kinds, x: 0, y: 0, prefix: "c") = {
  for (i, kind) in kinds.enumerate() {
    (comp((x + i, y), prefix + str(i), kind),)
    if i > 0 { (couple(prefix + str(i - 1), prefix + str(i)),) }
  }
}

// 隙間なく並べた n 個の区画（1 始まりの番号）。mark の番号を赤で囲み、両端と mark に番号を書く。
// 名前は "cell<番号>"。..cells(...) で渡す。
#let cells(n, mark: none, w: 8mm) = range(1, n + 1).map(i => node(
  (i, 0),
  if i in (1, n, mark) { text(fill: if i == mark { red } else { black })[#i] },
  name: label("cell" + str(i)),
  shape: rect,
  width: w,
  height: w,
  inset: 0pt,
  stroke: if i == mark { 1pt + red } else { 0.8pt },
  layer: if i == mark { 1 } else { 0 },
))
