// 7 区画の木。HH$'$ から二本の枝が分かれ、それぞれ HH と passive が続く。左端へ電流を入れる。
#import "../parts/style.typ": style
#import "../parts/compartments.typ": *
#show: style

#compartments(
  ..chain(("passive", "hh", "hh2")),
  ..chain(("hh", "passive"), x: 3, y: -0.6, prefix: "u"),
  ..chain(("hh", "passive"), x: 3, y: 0.6, prefix: "l"),
  couple("c2", "u0"),
  couple("c2", "l0"),
  ..membrane("c0", $I_"inj"$, into: true),
)
