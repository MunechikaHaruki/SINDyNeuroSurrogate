// 評価に入れる電流の形（スライド用）。定常電流、Kistler の揺らぐ電流、Kepler 図 5（過分極から脱分極へ）、Kepler 図 8（準周期）を小さな波形で並べる。
// 形を見せるだけの模式で、値は実際の電流の比率をなぞらない。
#import "../parts/style.typ": style
#import "../parts/signals.typ": plot
#show: style
#set text(size: 16pt)

#let w = 60mm
#let h = 9mm
#let stroke = 1.2pt + rgb("#e8870e")

// 定常電流：途中から一定
#let steady = ((0, 0.1), (0.1, 0.1), (0.1, 0.9), (0.9, 0.9), (0.9, 0.1), (1, 0.1))
// Kistler の揺らぐ電流：一定の間隔で引いた乱数を線でつなぐ（決まった値で描く）
#let knots = (0.5, 0.8, 0.3, 0.6, 0.1, 0.9, 0.4, 0.7, 0.2, 0.55, 0.85, 0.35, 0.65, 0.15, 0.5, 0.75, 0.3, 0.6, 0.45, 0.8, 0.25)
#let kistler = knots.enumerate().map(((i, v)) => (i / (knots.len() - 1), v))
// Kepler 図 5：過分極してから脱分極へ切り替える
#let switch = ((0, 0.5), (0.1, 0.5), (0.1, 0.05), (0.3, 0.05), (0.3, 0.85), (1, 0.85))
// Kepler 図 8：周期の比が無理数の 2 つのサインの和
#let quasi = range(121).map(i => {
  let t = i / 120
  (t, 0.5 + 0.3 * (calc.sin(2 * calc.pi * 4 * t) + 0.5 * calc.sin(2 * calc.pi * 4 * calc.sqrt(2) * t)) / 1.5)
})

#grid(
  columns: 2,
  column-gutter: 5mm,
  row-gutter: 5mm,
  align: (right + horizon, left + horizon),
  [定常電流], plot(steady, w, h, stroke),
  [揺らぐ電流（Kistler）], plot(kistler, w, h, stroke),
  [過分極 → 脱分極（Kepler）], plot(switch, w, h, stroke),
  [準周期（Kepler）], plot(quasi, w, h, stroke),
)
