// README banner / GitHub social preview, 1280 x 640 px (640 x 320 pt at 144 ppi).
// Rendered by make_banner.py; the curves are real predictions (banner_data.json).
#let d = json("banner_data.json")
#let bg = rgb("#0b1324")
#let ink = rgb("#f1f5f9")
#let muted = rgb("#94a3b8")
#let series = (linear: rgb("#3987e5"), xgboost: rgb("#ee7a45"), network_ensemble: rgb("#22b483"))

#set page(width: 640pt, height: 320pt, margin: 0pt, fill: bg)
#set text(font: ("Avenir Next", "Helvetica Neue"), fill: ink)

// soft glow behind the chart
#place(right + horizon, dx: 40pt, circle(radius: 190pt, fill: gradient.radial(rgb("#1e3a5f").transparentize(20%), bg, radius: 50%)))

// ---------------------------------------------------------------- chart (right)
#let cw = 300pt
#let ch = 176pt
#let x0 = d.at.first()
#let x1 = d.at.last()
#let ys = d.curves.values().flatten()
#let y0 = calc.min(..ys) - 4
#let y1 = calc.max(..ys) + 4
#let px(v) = (v - x0) / (x1 - x0) * cw
#let py(v) = ch - (v - y0) / (y1 - y0) * ch

#place(top + left, dx: 312pt, dy: 66pt, box(width: cw, height: ch, {
  // training range of AT
  place(dx: px(d.train.min), rect(width: px(d.train.max) - px(d.train.min), height: ch,
        fill: white.transparentize(93%)))
  place(dx: px(d.train.min) + 4pt, dy: 4pt, text(size: 7pt, fill: muted)[training range])
  for (name, colour) in series {
    let ys = d.curves.at(name)
    place(curve(stroke: (paint: colour, thickness: 2.2pt, join: "round", cap: "round"),
      curve.move((px(d.at.first()), py(ys.first()))),
      ..d.at.zip(ys).slice(1).map(((x, y)) => curve.line((px(x), py(y)))),
    ))
  }
  // axis
  place(dy: ch, line(length: cw, stroke: 0.5pt + muted.transparentize(40%)))
  for t in (0, 10, 20, 30, 40) {
    place(dx: px(t) - 10pt, dy: ch + 4pt, box(width: 20pt, align(center, text(size: 7pt, fill: muted)[#t °C])))
  }
}))
#place(top + left, dx: 312pt, dy: 36pt, block(width: cw, text(size: 8.5pt, fill: muted)[
  Three models, swept across temperature: they agree inside the training data
  and split apart outside it
]))
#place(top + left, dx: 312pt, dy: 262pt, {
  set text(size: 8pt, fill: muted)
  for (name, label) in (("linear", "Linear"), ("xgboost", "XGBoost"), ("network_ensemble", "Network average")) {
    box(baseline: -1.6pt, line(length: 12pt, stroke: 2.2pt + series.at(name)))
    h(4pt); label; h(12pt)
  }
})

// ---------------------------------------------------------------- text (left)
#place(top + left, dx: 34pt, dy: 40pt, block(width: 262pt, {
  text(size: 9pt, fill: rgb("#7dd3fc"), weight: "bold", tracking: 0.08em)[MACHINE LEARNING · ENERGY]
  v(6pt)
  text(size: 26pt, weight: "bold")[ThermoPredict-AI]
  v(0pt)
  text(size: 12pt, fill: rgb("#cbd5e1"))[Predicting a power plant's electrical output from the weather]
  v(12pt)
  let stat(value, label) = box(width: 124pt, inset: (y: 3pt))[
    #text(size: 17pt, weight: "bold")[#value] \
    #text(size: 8pt, fill: muted)[#label]
  ]
  grid(columns: 2, row-gutter: 6pt,
    stat[2.93 MW][test RMSE (R² 0.970)],
    stat[8 models][4 families, compared by CV],
    stat[39][predictions made in advance],
    stat[From scratch][verified against libraries],
  )
}))
#place(bottom + left, dx: 34pt, dy: -22pt, text(size: 8.5pt, fill: muted)[
  NumPy · XGBoost · PyTorch · FastAPI · React · Typst
  #h(10pt) #text(fill: rgb("#7dd3fc"))[thermopredict-dashboard.vercel.app]
])
