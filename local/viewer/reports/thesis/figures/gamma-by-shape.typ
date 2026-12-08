// 表：細胞の形ごとの Γ（実験 limits-by-net、PCA + SINDy）。文中で値を引くときは gamma を使う。
#import "../api.typ": ask, fixed

#let net = (experiment: "limits-by-net")
#let shapes = (
  "soma だけ": "soma",
  "c07 だけ": "c07",
  "c09 だけ": "c09",
  "c07 + soma": "c07+soma",
  "soma + c09": "soma+c09",
  "7 区画": "c05+c06+c07+soma+c09+c10+c11",
)

/// 答え d から、細胞の形 shape を model で置き換えたときの Γ。発散か未定義なら —。
#let pick(d, shape, model) = {
  let cell = d.series.find(s => s.input.starts-with("traub19." + shapes.at(shape) + "-")).cells.at(model).first()
  if cell.gamma == none { [—] } else { fixed(cell.gamma) }
}
#let gamma(shape, model) = ask("compare", net, d => pick(d, shape, model))

#let gamma-by-shape = figure(
  ask("compare", net, d => table(
    columns: 3,
    align: (left, right, right),
    stroke: none,
    table.hline(),
    table.header([細胞の形], [h+n], [h+n+c]),
    table.hline(stroke: 0.5pt),
    ..for s in shapes.keys() { (s, pick(d, s, "pca-sindy.h+n"), pick(d, s, "pca-sindy.h+n+c")) },
    table.hline(),
  )),
  kind: table,
  caption: [細胞の形ごとの $Gamma$（PCA + SINDy）],
)
