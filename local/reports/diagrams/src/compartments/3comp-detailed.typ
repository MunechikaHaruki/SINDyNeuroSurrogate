// dend・soma・axon の 3 区画と、区画をまたぐ電流、膜を通る電流、各区画の状態変数。
#import "../parts/style.typ": style
#import "../parts/compartments.typ": *
#show: style

#let state(pos, body) = node(pos, body, stroke: none)

#compartments(
  spacing: (40mm, 3mm),
  comp((0, 0), "dend", [dend]),
  comp((1, 0), "soma", [soma]),
  comp((2, 0), "axon", [axon]),
  edge(
    <dend>,
    <soma>,
    "-|>",
    label: $I_("dend" -> "soma") = g_"pre" (V_"dend" - V_"soma")$,
    label-side: left,
  ),
  edge(
    <soma>,
    <axon>,
    "-|>",
    label: $I_("soma" -> "axon") = g_"post" (V_"soma" - V_"axon")$,
    label-side: left,
  ),
  ..membrane("dend", $I_"ext"$, dx: -5mm, into: true),
  ..membrane("dend", $I_"leak"$, dx: 5mm),
  ..membrane("soma", $I_"ion" (m, h, n)$, dx: -8mm, into: true),
  ..membrane("soma", $I_"leak"$, dx: 8mm),
  ..membrane("axon", $I_"leak"$),
  state((0, 1), $V_"dend"$),
  state((1, 1), [$V_"soma"$, $m, h, n$（隠れ変数）]),
  state((2, 1), $V_"axon"$),
  state((1, 2), [soma のイオンチャネルは HH モデルと同じ]),
)
