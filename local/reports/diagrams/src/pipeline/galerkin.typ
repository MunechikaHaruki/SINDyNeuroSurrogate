// Galerkin 射影（スライド用）。ゲートの空間 (h, n, c) に PCA の直線を引き、① 直線の上の点（z の値）へ戻し、② 元の式が決めるゲートの速さ ẋ を出し、③ それを直線の向きへ射影して ż にする手続きを図の中に書く。
// 色は step-hnc.typ と同じ：黒＝Traub の式のまま、青＝圧縮するゲートとまとめた z。3 次元は斜めの投影で描く（c 軸を右奥へ倒す）。
#import "@preview/cetz:0.3.4": canvas, draw
#import "../parts/style.typ": style
#show: style
#set text(size: 16pt)

#let blue = rgb("#3333b3")
#let gray = rgb("#888888")

// 3 次元のベクトルの計算と、紙面への斜めの投影
#let add(a, b) = a.zip(b).map(((x, y)) => x + y)
#let times(a, k) = a.map(x => x * k)
#let inner(a, b) = a.zip(b).map(((x, y)) => x * y).sum()
#let P(v) = (v.at(0) + 0.5 * v.at(2), v.at(1) + 0.35 * v.at(2))

// PCA の直線 x = μ + w z（w は単位ベクトル）、今の z の点 p、元の式の速さ ẋ、その射影 ż w。
// 名前の mean は数式の μ（mu）と重ならないように付ける
#let mean = (3.8, 1.0, 1.5)
#let w = times((2.0, 0.7, 0.8), 1 / calc.sqrt(4.0 + 0.49 + 0.64))
#let p = add(mean, times(w, 1.2))
#let xdot = (0.6, 2.6, 0.2)
#let zdot = inner(w, xdot)
#let v = add(p, xdot)
#let q = add(p, times(w, zdot))

#canvas(length: 1cm, {
  import draw: *
  let o = (0, 0, 0)
  // 軸
  line(P(o), P((10, 0, 0)), mark: (end: "stealth"), stroke: 1pt)
  line(P(o), P((0, 6, 0)), mark: (end: "stealth"), stroke: 1pt)
  line(P(o), P((0, 0, 4)), mark: (end: "stealth"), stroke: 1pt)
  content(P((10.2, 0, 0)), text(fill: blue, $h$), anchor: "west")
  content(P((0, 6.2, 0)), text(fill: blue, $n$), anchor: "south")
  content(P((0, 0, 4.2)), text(fill: blue, $c$), anchor: "south-west")
  // PCA の射影軸
  line(P(add(mean, times(w, -1.5))), P(add(mean, times(w, 5.5))), stroke: 2pt + blue)
  content(P(add(mean, times(w, 5.6))), text(fill: blue)[PCA の射影軸], anchor: "west")
  // ① z からゲートへ戻す（直線の上の点）
  circle(P(p), radius: 0.12, fill: blue, stroke: none)
  content(add(P(p), (-0.2, 0.2)), text(fill: blue)[① $z$ から $h, n, c$ へ戻す], anchor: "south-east")
  // ② 元の式で速さ ẋ
  line(P(p), P(v), mark: (end: "stealth"), stroke: 1.5pt)
  content(add(P(v), (0.2, 0)), [② 元の式でゲートの速さ], anchor: "south-west")
  // ③ 直線の向きへ射影して ż
  line(P(v), P(q), stroke: (paint: gray, dash: "dashed", thickness: 1pt))
  line(P(p), P(q), mark: (end: "stealth"), stroke: 3pt + blue)
  content(add(P(q), (0.1, -0.35)), text(fill: blue)[③ 射影軸の向きへ射影], anchor: "north-west")
})
