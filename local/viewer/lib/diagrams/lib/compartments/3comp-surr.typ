// 3 区画の鎖の HH を代理モデルに置き換える。左が元のモデル、右が置き換えたモデル。
#import "../parts/style.typ": style
#import "../parts/compartments.typ": *
#show: style

#compartments(
  ..chain(("passive", "hh", "passive"), prefix: "a"),
  ..membrane("a0", $I_"inj"$, into: true),
  edge((2.6, 0), (3.4, 0), "=>", stroke: 1.2pt),
  ..chain(("passive", "surr", "passive"), x: 4, prefix: "b"),
  ..membrane("b0", $I_"inj"$, into: true),
)
