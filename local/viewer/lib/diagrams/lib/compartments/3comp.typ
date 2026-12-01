// 3 区画の鎖。HH の両側に passive をつなぎ、左端へ電流を入れる。
#import "../parts/style.typ": style
#import "../parts/compartments.typ": *
#show: style

#compartments(
  ..chain(("passive", "hh", "passive")),
  ..membrane("c0", $I_"inj"$, into: true),
)
