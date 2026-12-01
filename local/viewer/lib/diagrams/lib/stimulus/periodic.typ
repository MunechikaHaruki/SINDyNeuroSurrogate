// 19 区画の Traub モデルの区画 9 に、周期的なパルス電流を入れる。
#import "../parts/style.typ": style
#import "../parts/compartments.typ": *
#import "../parts/signals.typ": overhang, pulses
#show: style

#diagram(
  spacing: (0mm, 8mm),
  edge-stroke: 0.8pt,
  ..cells(19, mark: 9),
  node(
    (9, -1),
    overhang(stack(
      spacing: 2mm,
      [periodic pulse (amplitude 20 µA/cm#super[2])],
      pulses((0, 1, 0, 1, 0, 1, 0), w: 60mm, stroke: 1pt + olive),
    )),
    inset: 0pt,
    name: <i>,
  ),
  edge(<i>, <cell9>, "-|>"),
)
