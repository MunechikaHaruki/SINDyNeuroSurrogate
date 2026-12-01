// 19 区画の Traub モデルに一定の電流を入れる。入れる区画は 8 と 9。
#import "../parts/style.typ": style
#import "../parts/compartments.typ": *
#import "../parts/signals.typ": overhang, pulses
#show: style

#diagram(
  spacing: (0mm, 8mm),
  edge-stroke: 0.8pt,
  ..cells(19, mark: 9),
  node(
    (8.5, -1),
    overhang(stack(spacing: 2mm, [constant current], pulses(
      (0, 1, 1, 1, 0),
      w: 50mm,
      stroke: 1pt + olive,
    ))),
    inset: 0pt,
    name: <i>,
  ),
  edge(<i>, <cell8>, "-|>"),
  edge(<i>, <cell9>, "-|>"),
)
