// 修論の入口。章の並びだけを持つ。体裁は style.typ、API の値は api.typ、図と表は figures/ に 1 つ 1 ファイル。組み方は build.ts。
#import "style.typ": thesis

// 表紙の情報は原稿に書かず、build.ts が渡す。無ければ ??
#let meta = {
  let given = sys.inputs.at("meta", default: "")
  if given == "" { (year: "令和??年度", kind: "??論文", title: "??", advisor: "??", affiliation: ("??",), author: "??") } else { json(bytes(given)) }
}
#show: thesis.with(..meta)

#include "chapters/intro.typ"
#include "chapters/background.typ"
#include "chapters/method.typ"
#include "chapters/result.typ"
#include "chapters/summary.typ"
#include "chapters/acknowledgement.typ"

// 文献は英語の書式（vol.、no.、and）で並べる
#set text(lang: "en")
#bibliography("refs.bib", title: "参考文献", style: "ieee")
