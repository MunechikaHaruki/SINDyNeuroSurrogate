// 図に置く波形の小さな絵。Typst の curve で描くので、fletcher のノードの中身にそのまま使える。
// 点は横 0〜1、縦 0〜1 に正規化して渡し、幅 w・高さ h の箱に引き伸ばす。

#let blue = rgb("#3333b3")
#let green = rgb("#2e8b3a")
#let orange = rgb("#e8870e")

#let plot(pts, w, h, stroke) = box(width: w, height: h, curve(
  stroke: stroke,
  curve.move((pts.at(0).at(0) * w, (1 - pts.at(0).at(1)) * h)),
  ..pts.slice(1).map(((x, y)) => curve.line((x * w, (1 - y) * h))),
))

// 膜電位らしいスパイク列。centers は 0〜1 のスパイクの時刻。
#let spikes(centers, w: 24mm, h: 6mm, stroke: 1pt + blue, n: 120) = plot(
  range(n + 1).map(i => {
    let t = i / n
    (
      t,
      calc.min(
        1.0,
        centers.map(c => calc.exp(-calc.pow((t - c) * 26, 2))).sum(),
      ),
    )
  }),
  w,
  h,
  stroke,
)

// ゲートや潜在変数らしい滑らかな波。
#let smooth(
  freq: 1.5,
  phase: 0.0,
  w: 24mm,
  h: 5mm,
  stroke: 1pt + black,
  n: 60,
) = plot(
  range(n + 1).map(i => {
    let t = i / n
    (t, 0.5 * (1 + calc.sin(2 * calc.pi * freq * t + phase)))
  }),
  w,
  h,
  stroke,
)

// 区間ごとに高さが変わる矩形波。levels は 0〜1 の高さの列。
#let pulses(levels, w: 40mm, h: 6mm, stroke: 1pt + orange) = plot(
  levels
    .enumerate()
    .map(((i, l)) => ((i / levels.len(), l), ((i + 1) / levels.len(), l)))
    .flatten()
    .chunks(2),
  w,
  h,
  stroke,
)

// 中身を幅 w の箱の中央に置き、左右へ食み出させる。格子の列が中身の幅で広がらないようにする。
// 食み出した分は図の外枠に数えられないので、図の内側に収まるところにだけ使う。ノードは inset: 0pt で置く。
#let overhang(body, w: 7mm) = context {
  let size = measure(body)
  box(width: w, height: size.height, place(center + horizon, box(
    width: size.width,
    body,
  )))
}
