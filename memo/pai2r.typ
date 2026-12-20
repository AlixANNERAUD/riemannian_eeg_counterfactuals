// PAI2R journal template: Typst port of the LaTeX class pai2r.cls (2026/09/29).
//
// The class options map to two parameters of `pai2r`:
//   submission / final       -> mode: "submission" or "final"
//   shortpaper / fullpaper   -> paper-type: "Short Paper" or "Full Paper"
//
// Fonts: URW Gothic replaces TeX Gyre Adventor (both derive from the same URW
// typeface) for the wordmark and the journal name. Latin Modern Roman, Sans and
// Mono replace the lmodern package. Latin Modern Math sets the equations.

#let pai-navy = rgb("#0B2D5B")
#let pai-blue = rgb("#2563EB")
#let pai-gray = rgb("#E5E7EB")
#let pai-text-gray = rgb("#5B6472")

#let wordmark-font = "URW Gothic"
#let serif-font = "Latin Modern Roman"
#let sans-font = "Latin Modern Sans"
#let mono-font = "Latin Modern Mono"
#let math-font = "Latin Modern Math"

#let journal-name = "Papers in Artificial Intelligence at INSA Rouen"

// LaTeX sizes of the 10 pt article class.
#let size-normal = 10pt
#let size-small = 9pt
#let size-footnote = 8pt
#let size-large = 12pt

// Journal identity: the wordmark "PAI" with a raised blue "2", then "R".
#let pai-wordmark() = {
  set text(font: wordmark-font, weight: "bold", size: 24pt, fill: pai-navy)
  [PAI]
  box(baseline: -0.64 * 0.5em, text(size: 12pt, fill: pai-blue)[2])
  [R]
}

#let header-block(mode, course, volume, issue-index, issue-info, article-id) = {
  let left-block = {
    pai-wordmark()
    v(-1pt, weak: true)
    linebreak()
    text(font: wordmark-font, size: size-footnote, fill: pai-text-gray, journal-name)
  }
  let right-lines = if mode == "submission" {
    ([Submission manuscript], course, [Academic year #volume])
  } else {
    ([Volume #volume, Issue #issue-index], issue-info, [Article ID: #article-id])
  }
  let right-block = {
    set align(right)
    set par(leading: 0.4em)
    set text(font: sans-font, size: size-footnote, fill: pai-text-gray)
    right-lines.join(linebreak())
  }
  grid(
    columns: (46%, 1fr, 47%),
    align: (left + top, center, right + top),
    left-block, [], right-block,
  )
  v(4pt)
  line(length: 100%, stroke: 0.8pt + pai-navy)
  v(10pt)
}

#let title-block(title, authors, affiliation, emails, paper-type, mode, after-authors) = {
  set align(left)
  set par(first-line-indent: 0pt, justify: false)
  block(text(size: 18pt, weight: "bold", fill: pai-navy, top-edge: "ascender", title))
  v(6pt)
  text(size: size-normal, authors)
  if after-authors != none {
    linebreak()
    text(size: size-small, after-authors)
  }
  v(2pt, weak: true)
  linebreak()
  text(size: size-small, affiliation)
  if emails != none and emails != "" {
    linebreak()
    text(font: mono-font, size: size-footnote, fill: pai-text-gray, emails)
  }
  v(6pt)
  grid(
    columns: (1fr, auto),
    text(font: wordmark-font, size: size-footnote, weight: "bold", fill: pai-blue, paper-type),
    if mode == "submission" {
      text(font: sans-font, size: size-footnote, fill: pai-text-gray)[For evaluation only - not yet published]
    },
  )
  v(9pt)
}

// Abstract environment: navy "Abstract" heading, then small text.
#let pai-abstract(body) = {
  v(-1pt)
  block(spacing: 0pt, text(weight: "bold", fill: pai-navy)[Abstract])
  v(2pt)
  set text(size: size-small)
  set par(first-line-indent: 0pt)
  body
  v(5pt)
}

#let pai-keywords(words) = {
  set par(first-line-indent: 0pt)
  text(size: size-small)[*Keywords:* #words]
  v(6pt)
}

// "Research artefacts" block with the code and data addresses.
#let paper-links(code: none, data: none) = {
  v(0.5em)
  set par(first-line-indent: 0pt, justify: false)
  block(spacing: 0.4em, text(size: size-small, weight: "bold", fill: pai-navy)[Research artefacts])
  set text(size: size-small)
  if code != none [Code: #link(code, raw(code))\ ]
  if data != none [Data: #data\ ]
}

// Booktabs rules for tables.
#let toprule = table.hline(stroke: 0.08em)
#let midrule = table.hline(stroke: 0.05em)
#let bottomrule = table.hline(stroke: 0.08em)

#let pai2r(
  title: [],
  authors: [],
  after-authors: none,
  affiliation: [INSA Rouen Normandie],
  emails: none,
  mode: "submission",
  paper-type: "Short Paper",
  course: [Advanced Deep Learning],
  volume: [2026-2027],
  issue-index: [1],
  issue-info: [Advanced Deep Learning],
  article-id: [DLA-2027-01],
  body,
) = {
  set document(title: title)
  set page(
    paper: "a4",
    margin: (top: 18mm, bottom: 18mm, left: 16mm, right: 16mm),
    columns: 2,
    footer: context {
      set align(center)
      set text(font: sans-font, size: size-footnote, fill: pai-text-gray)
      counter(page).display()
    },
    footer-descent: 30%,
  )
  set columns(gutter: 6.5mm)
  set text(font: serif-font, size: size-normal, lang: "en")
  set par(justify: true, leading: 0.55em, spacing: 0.55em, first-line-indent: (amount: 1em, all: false))
  show raw: set text(font: mono-font, size: 1.1em)
  show math.equation: set text(font: math-font)
  set math.equation(numbering: "(1)")
  set list(indent: 0pt, body-indent: 0.5em, spacing: 0.55em)
  set enum(indent: 0pt, body-indent: 0.5em, spacing: 0.55em)
  show link: set text(fill: black)

  // Section headings: bold, navy, numbered (titlesec settings of the class).
  set heading(numbering: "1.1")
  show heading: it => {
    let number = if it.numbering != none { counter(heading).display(it.numbering) }
    let size = if it.level == 1 { size-large } else { size-normal }
    let colour = if it.level <= 2 { pai-navy } else { black }
    let gap = if it.level == 1 { 0.55em } else { 0.5em }
    let above = if it.level == 1 { 1.25em } else { 1.0em }
    let below = if it.level == 1 { 0.55em } else { 0.4em }
    set par(first-line-indent: 0pt, justify: false)
    set text(size: size, weight: "bold", fill: colour)
    block(above: above, below: below, sticky: true, {
      if number != none {
        number
        h(gap)
      }
      it.body
    })
  }

  // Captions: small text, bold label.
  show figure.caption: it => {
    set text(size: size-small)
    set par(first-line-indent: 0pt, justify: true)
    let label = [#it.supplement #context it.counter.display(it.numbering)#it.separator]
    align(left, [*#label*#it.body])
  }
  set figure.caption(separator: ": ")
  show figure.where(kind: table): set figure.caption(position: top)
  show figure: set block(spacing: 10pt)
  set table(stroke: none, inset: (x: 4pt, y: 2.2pt))
  show table: set text(size: size-small)

  // Title block across the two columns (\twocolumn[...] in the class).
  place(top, float: true, scope: "parent", clearance: 0pt, {
    header-block(mode, course, volume, issue-index, issue-info, article-id)
    title-block(title, authors, affiliation, emails, paper-type, mode, after-authors)
  })

  body
}
