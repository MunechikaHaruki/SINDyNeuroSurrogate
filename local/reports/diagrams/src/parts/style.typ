// 図の紙面と字体。文字はスライドの本文と同じゴシック（ヒラギノ角ゴ）、数式は Computer Modern にし、紙面は図の大きさに合わせる。
// 修論（本文は明朝）にも同じ図を置く。論文でも図の中の字はゴシックで組むのが普通なので、書き出しは 1 種類にする。
#let style(body) = {
  set page(width: auto, height: auto, margin: 4pt, fill: none)
  set text(font: "Hiragino Sans", size: 10pt)
  show math.equation: set text(font: "New Computer Modern Math")
  body
}
