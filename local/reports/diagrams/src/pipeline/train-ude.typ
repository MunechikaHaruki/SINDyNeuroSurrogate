// UDE の補正の係数 ξ の推定（スライド用）。元のモデルの軌道を 20 ms の窓に切り、窓の始めの状態から置き換えた細胞を走らせ、
// 膜電位 V̂(t) を元のモデルの V(t) に重ねる二乗誤差を、走らせた計算を通して ξ で微分し、勾配法で ξ を更新する繰り返し。
// 色は step-ude.typ と同じ：黒＝Traub の式のまま、赤＝学習するもの（ξ）。
#import "@preview/fletcher:0.5.8" as fletcher: diagram, edge, node
#import "../parts/style.typ": style
#show: style
#set text(size: 28pt)

#let red = rgb("#d62728")

#let block(pos, body, name, ..args) = node(
  pos,
  pad(y: 5pt, body),
  name: name,
  stroke: 1pt,
  inset: 10pt,
  shape: rect,
  ..args,
)

#align(center, diagram(
  spacing: (30mm, 22mm),
  edge-stroke: 1pt,
  // 元のモデル → 走らせる → 損失
  block(
    (0, 0),
    [元のモデル \ #text(size: 24pt)[7 区画の細胞・学習電流]],
    <orig>,
  ),
  block(
    (1, 0),
    [置き換えた細胞を 20 ms 走らせる \ #text(size: 24pt)[1 刻み（補正 #text(fill: red, $xi$) を含む）を 2000 回]],
    <sim>,
    stroke: 1pt + red,
  ),
  block(
    (2, 0),
    [損失 \ #text(size: 24pt)[$L(#text(fill: red, $xi$)) = sum_"窓" integral (hat(V)(t) - V(t))^2 d t$]],
    <loss>,
  ),
  // 勾配と更新（上で ξ に戻す）
  block(
    (2, -1),
    [勾配 $(partial L) / (partial #text(fill: red, $xi$))$ \ #text(size: 24pt)[走らせた計算を通して自動微分]],
    <grad>,
  ),
  block(
    (1, -1),
    [#text(fill: red, $xi$) を更新 \ #text(size: 24pt)[勾配法（Adam）]],
    <update>,
    stroke: 1pt + red,
  ),

  edge(
    <orig>,
    <sim>,
    "-|>",
    label: text(size: 24pt)[窓の始め \ の状態],
    label-side: left,
  ),
  edge(<sim>, <loss>, "-|>", label: $hat(V)(t)$, label-side: left),
  edge(
    <orig>,
    (0, 0.9),
    (2, 0.9),
    <loss>,
    "-|>",
    label: $V(t)$,
    label-pos: 0.5,
    label-side: right,
  ),
  edge(<loss>, <grad>, "-|>"),
  edge(<grad>, <update>, "-|>"),
  edge(<update>, <sim>, "-|>"),
))
