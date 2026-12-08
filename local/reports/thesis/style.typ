// 修論の体裁：紙面、書体、表紙、目次、見出し（章は改ページ）、章ごとの図表と式の番号、キャプションの位置（表は上、図は下）。

/// 章の番号を頭に付けた番号（1.2）。loc は番号を付ける図・表・式の場所。
#let in-chapter(n, loc) = numbering("1.1", counter(heading).at(loc).first(), n)

#let cover(year, kind, title, advisor, affiliation, author) = page(numbering: none, align(center)[
  #v(1cm)
  #text(17pt, year)
  #v(1cm)
  #text(25pt, kind)
  #v(2cm)
  #text(21pt, title)
  #v(4cm)
  #text(17pt)[指導教員　#advisor]
  #v(1cm)
  #text(14pt, affiliation.join(linebreak()))
  #v(0.5cm)
  #text(17pt, author)
])

/// 表紙の情報のうち修論が使わない欄（スライドの学年と研究室）は rest で受けて捨てる。
#let thesis(year: "", kind: "", title: "", advisor: "", affiliation: (), author: "", ..rest, body) = {
  set document(title: title, author: author)
  set page(paper: "a4", margin: (x: 25mm, y: 30mm), numbering: "1")
  set text(font: ("New Computer Modern", "Hiragino Mincho ProN"), size: 11pt, lang: "ja")
  set par(justify: true, leading: 0.9em, spacing: 0.9em, first-line-indent: (amount: 1em, all: true))

  set heading(numbering: "1.1")
  show heading: set text(font: "Hiragino Kaku Gothic ProN", weight: "bold")
  show heading: set block(above: 1.8em, below: 1.2em)
  show heading.where(level: 1): it => {
    pagebreak(weak: true)
    for kind in (image, table) { counter(figure.where(kind: kind)).update(0) }
    counter(math.equation).update(0)
    block(above: 2em, below: 2em, text(20pt)[#if it.numbering != none [第 #counter(heading).display("1") 章#h(1em)]#it.body])
  }

  set figure(numbering: n => in-chapter(n, here()))
  set math.equation(numbering: n => "(" + in-chapter(n, here()) + ")")
  show figure.where(kind: table): set figure.caption(position: top)
  show figure.caption: set text(10pt)
  show figure: set block(above: 2em, below: 2em)
  set figure(gap: 1em)
  // 参照の番号は、参照した所ではなく図・表・式のある章で付ける
  show ref: it => {
    let el = it.element
    if el == none or el.func() not in (figure, math.equation) { return it }
    let loc = el.location()
    let (name, count) = if el.func() == figure { (el.supplement, el.counter) } else { ([式], counter(math.equation)) }
    link(loc)[#name #in-chapter(count.at(loc).first(), loc)]
  }

  cover(year, kind, title, advisor, affiliation, author)
  counter(page).update(1)
  outline(title: "目次", depth: 2, indent: 1em)
  body
}
