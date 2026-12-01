// 図の紙面と字体。本文と同じ字体にし、紙面は図の大きさに合わせる。
#let style(body) = {
  set page(width: auto, height: auto, margin: 4pt, fill: none)
  set text(font: ("New Computer Modern", "Hiragino Mincho ProN"), size: 10pt)
  body
}
