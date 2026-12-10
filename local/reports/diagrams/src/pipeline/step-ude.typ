// UDE の代理モデルの 1 刻み（スライド用）。z を PCA で h, n, c に戻し、元のゲートの式で速さを出して PCA で z の速さへ圧縮し直す（Galerkin 射影）。そこに補正（SINDy と同じ項、係数 ξ を学習）を足して dz/dt にする。
// 色は step-hnc.typ と同じ：黒＝Traub の式のまま、青＝圧縮するゲート h, n, c とまとめた z、赤＝学習するモデル。
#import "@preview/fletcher:0.5.8" as fletcher: diagram, edge, node
#import "../parts/style.typ": style
#show: style
#set text(size: 28pt)

#let red = rgb("#d62728")
#let blue = rgb("#3333b3")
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
#let joint(pos) = node(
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
    spacing: (6mm, 8mm),
    edge-stroke: 1pt,
    node((0, 0), text(fill: blue, $z(t)$), name: <zin>),
    node((0, 2.6), $V(t)$, name: <vin>),
    node(
      (0, 4),
      [$x(t)$ \ #text(size: 24pt)[残りの状態 \ $m, a, b, dots$]],
      name: <xin>,
    ),

    // 補正（学習する）
    block(
      (3, -1),
      [補正 \ #text(size: 24pt)[$sum_k xi_k thin theta_k (V, z)$ \ $theta_k$：SINDy と同じ基底関数]],
      <cor>,
      stroke: 1pt + red,
    ),
    // Galerkin 射影：戻して、元の式で動かして、圧縮し直す
    node((3, 0.3), text(size: 24pt)[Galerkin 射影]),
    block(
      (2, 1),
      [復元（PCA） \ #text(size: 24pt)[$z -> #hnc$]],
      <dec>,
      stroke: 1pt + red,
      shape: fletcher.shapes.trapezium.with(dir: left, angle: 25deg),
      inset: 8pt,
    ),
    block(
      (3, 1),
      [元のゲートの式 \ #text(size: 24pt)[#hnc $->$ #text(fill: blue, $dot(h), dot(n), dot(c)$)]],
      <gate>,
    ),
    block(
      (4, 1),
      [圧縮（PCA） \ #text(size: 24pt)[#text(fill: blue, $dot(h), dot(n), dot(c)$) $->$ #text(fill: blue, $dot(z)$)]],
      <enc>,
      stroke: 1pt + red,
      shape: fletcher.shapes.trapezium.with(dir: right, angle: 25deg),
      inset: 8pt,
    ),
    node((5, 0), $+$, name: <sum>, shape: circle, stroke: 1pt, inset: 3pt),

    block(
      (5, 2.6),
      $display(C (d V) / (d t) = -I_"ion" (V, #hnc, x) + I_"inj")$,
      <dv>,
    ),
    block(
      (5, 4),
      $display((d x) / (d t) = alpha_x (V)(1 - x) - beta_x (V) x)$,
      <dx>,
    ),
    block(
      (6, 2),
      [前進 Euler \ #text(size: 24pt)[$Delta t = 0.01 "ms"$]],
      <ode>,
      enclose: ((6, 0), (6, 4)),
    ),
    node((7, 0), text(fill: blue, $z(t + Delta t)$), name: <zout>),
    node((7, 2.6), $V(t + Delta t)$, name: <vout>),
    node((7, 4), $x(t + Delta t)$, name: <xout>),

    // z は補正と復元へ
    joint((1, 0)),
    edge(<zin>, (1, 0)),
    edge((1, 0), (1, -1), <cor>, "-|>"),
    edge((1, 0), (1, 1), <dec>, "-|>"),
    // 戻した h, n, c はゲートの式と膜電位の式へ
    edge(<dec>, <gate>, "-|>"),
    joint((2.5, 1)),
    edge((2.5, 1), (2.5, 1.8), (5, 1.8), <dv>, "-|>", label: hnc, label-pos: 0.75, label-side: left),
    edge(<gate>, <enc>, "-|>"),
    edge(<enc>, (5, 1), <sum>, "-|>"),
    edge(<cor>, (5, -1), <sum>, "-|>"),
    // V は膜電位の式と、ゲートの式と、補正へ
    edge(<vin>, <dv>, "-|>"),
    joint((0.5, 2.6)),
    edge((0.5, 2.6), (0.5, -0.75), (3, -0.75), "-|>", snap-to: (none, <cor>), crossing: true, crossing-thickness: 16),
    joint((3, 2.6)),
    edge((3, 2.6), (3, 1), "-|>", snap-to: (none, <gate>), crossing: true, crossing-thickness: 16),
    edge(<xin>, <dx>, "-|>"),
    edge(<dx>, <dv>, "-|>"),
    edge(<sum>, (6, 0), "-|>", snap-to: (auto, <ode>), label: text(fill: blue, $display((d z) / (d t))$), label-side: left),
    edge(<dv>, (6, 2.6), "-|>", snap-to: (auto, <ode>)),
    edge(<dx>, (6, 4), "-|>", snap-to: (auto, <ode>)),
    edge((6, 0), <zout>, "-|>", snap-to: (<ode>, auto)),
    edge((6, 2.6), <vout>, "-|>", snap-to: (<ode>, auto)),
    edge((6, 4), <xout>, "-|>", snap-to: (<ode>, auto)),
  ),
  text(
    size: 28pt,
  )[黒：Traub の式のまま　#text(fill: blue)[青：圧縮するゲート $h, n, c$ と、まとめた $z$]　#text(fill: red)[赤：学習するモデル]],
))
