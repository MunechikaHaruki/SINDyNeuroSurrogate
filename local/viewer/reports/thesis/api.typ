// 計算する機械の API の値を、原稿の中で頼んでその場で描く。
//   #ask("compare", (experiment: "limits-by-net"), d => …答え d から作る数字・表・図…)
// Typst は通信できないので、build.ts が原稿の ask を集めて先に API へ頼み、答えを data.json に置く。
#let answers = if sys.inputs.at("pass", default: "") == "ask" { none } else { json("data.json") }

#let ask(op, body, draw) = {
  [#metadata((op: op, body: body)) <ask>]
  if answers != none { [#draw(answers.at(op + json.encode(body, pretty: false)))] }
}

/// 小数 2 桁にそろえた文字（1 は 1.00）。
#let fixed(x) = {
  let n = int(calc.round(calc.abs(x) * 100))
  let cents = str(calc.rem(n, 100))
  if x < 0 and n > 0 { "−" }
  str(calc.quo(n, 100)) + "." + "0" * (2 - cents.len()) + cents
}
