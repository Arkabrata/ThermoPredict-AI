import { useEffect, useLayoutEffect, useRef, useState } from 'react'
import { postJson, type Inputs, type ModelName, type ModelsResponse } from './api'

const FEATURES = ['AT', 'V', 'AP', 'RH'] as const
type Feature = (typeof FEATURES)[number]
const N_POINTS = 200
const HEIGHT = 300
const SERIES: Record<ModelName, string> = {
  // colour follows the model (fixed slots), never its rank
  linear: 'var(--series-1)',
  xgboost: 'var(--series-2)',
  network_ensemble: 'var(--series-3)',
}

/** n evenly spaced points with both ends exact: lo + (hi − lo)·i/(n − 1) can overshoot hi in the
 *  last digit (100.20000000000002 for RH), which the API rightly rejects. */
function linspace(lo: number, hi: number, n: number): number[] {
  return Array.from({ length: n }, (_, i) => (i === n - 1 ? hi : Math.min(lo + ((hi - lo) * i) / (n - 1), hi)))
}

/** Round-number ticks covering [lo, hi]. */
function niceTicks(lo: number, hi: number, count: number): number[] {
  const raw = (hi - lo) / count
  const mag = 10 ** Math.floor(Math.log10(raw))
  const r = raw / mag
  const step = (r >= 7.5 ? 10 : r >= 3.5 ? 5 : r >= 1.5 ? 2 : 1) * mag
  const ticks: number[] = []
  for (let v = Math.ceil(lo / step) * step; v <= hi + step * 1e-9; v += step) ticks.push(Number(v.toFixed(10)))
  return ticks
}

const label = (v: number) => String(Number(v.toFixed(6)))

function useWidth<T extends HTMLElement>() {
  const ref = useRef<T>(null)
  const [width, setWidth] = useState(640)
  useLayoutEffect(() => {
    const el = ref.current
    if (!el) return
    const observer = new ResizeObserver(([entry]) => setWidth(entry.contentRect.width))
    observer.observe(el)
    return () => observer.disconnect()
  }, [])
  return [ref, width] as const
}

type Sweep = {
  key: string
  feature: Feature
  x: number[]
  y: Record<string, number[]>
  started: number
  fetchMs: number
}

/**
 * One input swept across its range (training range ± 15%, inside what the API accepts),
 * the other three held at the panel's values; every served model via /predict/batch.
 */
export default function SweepChart({
  info,
  models,
  inputs,
}: {
  info: ModelsResponse
  models: ModelName[]
  inputs: Inputs | null
}) {
  const [feature, setFeature] = useState<Feature>('AT')
  const [sweep, setSweep] = useState<Sweep | null>(null)
  const [error, setError] = useState<{ key: string; message: string } | null>(null)
  const timingRef = useRef<HTMLSpanElement>(null)
  const [hover, setHover] = useState<number | null>(null)
  const [wrapRef, width] = useWidth<HTMLDivElement>()

  const train = info.training_range[feature]
  const accepted = info.accepted_range[feature]
  const pad = 0.15 * (train.max - train.min)
  const lo = Math.max(train.min - pad, accepted.min)
  const hi = Math.min(train.max + pad, accepted.max)
  const key = inputs ? JSON.stringify([feature, inputs]) : ''

  useEffect(() => {
    if (!key) return
    const [, held] = JSON.parse(key) as [Feature, Inputs]   // the key carries the inputs: one source
    const x = linspace(lo, hi, N_POINTS)
    const rows = x.map((v) => ({ ...held, [feature]: v }))
    const controller = new AbortController()
    const timer = setTimeout(() => {
      const started = performance.now()
      Promise.all(models.map((model) => postJson('/predict/batch', { rows, model }, controller.signal)))
        .then((responses) => {
          const y = Object.fromEntries(models.map((m, i) => [m, responses[i].predictions.map((p) => p.PE_MW)]))
          setSweep({ key, feature, x, y, started, fetchMs: performance.now() - started })
        })
        .catch((err: unknown) => {
          if (err instanceof DOMException && err.name === 'AbortError') return
          setError({ key, message: err instanceof Error ? err.message : String(err) })
        })
    }, 150)
    return () => {
      clearTimeout(timer)
      controller.abort()
    }
  }, [key, feature, lo, hi, models])

  // Time from request to the new chart being in the page: measured when React has committed it
  // (layout effect). Painting follows on the next frame; frames aren't used for timing because
  // browsers throttle them on hidden pages.
  // Written straight into its element: a measurement, not state (no extra render).
  useLayoutEffect(() => {
    if (!sweep || !timingRef.current) return
    const totalMs = performance.now() - sweep.started
    timingRef.current.textContent = ` · updated in ${totalMs.toFixed(0)} ms (requests ${sweep.fetchMs.toFixed(0)} ms)`
  }, [sweep])

  // For checking in development only (compared against the Python serving code).
  useEffect(() => {
    if (import.meta.env.DEV && sweep) (window as unknown as { __sweep: Sweep }).__sweep = sweep
  }, [sweep])

  const current = sweep && sweep.key === key ? sweep : null
  const shown = current ?? (sweep && sweep.feature === feature ? sweep : null) // dimmed while updating

  // ---------------------------------------------------------------- layout
  const narrow = width < 480
  const m = { top: 14, right: narrow ? 12 : 120, bottom: 40, left: 52 }
  const w = Math.max(width - m.left - m.right, 50)
  const h = HEIGHT - m.top - m.bottom
  const ys = shown ? models.flatMap((name) => shown.y[name]) : [0, 1]
  const y0 = Math.min(...ys)
  const y1 = Math.max(...ys)
  const ypad = Math.max((y1 - y0) * 0.08, 1)
  const [ylo, yhi] = [y0 - ypad, y1 + ypad]
  const sx = (v: number) => m.left + ((v - lo) / (hi - lo)) * w
  const sy = (v: number) => m.top + (1 - (v - ylo) / (yhi - ylo)) * h
  const path = (xs: number[], vs: number[]) =>
    xs.map((v, i) => `${i ? 'L' : 'M'}${sx(v).toFixed(1)},${sy(vs[i]).toFixed(1)}`).join('')

  // Direct labels at the right end, nudged apart so they never overlap.
  const ends = shown
    ? models
        .map((name) => ({ name, y: sy(shown.y[name][shown.y[name].length - 1]) }))
        .sort((a, b) => a.y - b.y)
    : []
  for (let i = 1; i < ends.length; i++) ends[i].y = Math.max(ends[i].y, ends[i - 1].y + 15)

  const hoverIndex =
    shown && hover !== null ? Math.round(((hover - lo) / (hi - lo)) * (shown.x.length - 1)) : null
  const hx = shown && hoverIndex !== null ? shown.x[hoverIndex] : null
  const outsideTraining = hx !== null && (hx < train.min || hx > train.max)

  return (
    <div className="sweep">
      <div className="sweep-head">
        <h3>How the prediction changes with one input</h3>
        <div role="radiogroup" aria-label="Input to sweep" className="segmented">
          {FEATURES.map((f) => (
            <button
              key={f}
              type="button"
              role="radio"
              aria-checked={f === feature}
              className={f === feature ? 'on' : undefined}
              onClick={() => setFeature(f)}
            >
              {f}
            </button>
          ))}
        </div>
      </div>
      <div className="legend" aria-hidden="true">
        {models.map((name) => (
          <span key={name}>
            <svg width="18" height="8">
              <line x1="0" y1="4" x2="18" y2="4" stroke={SERIES[name]} strokeWidth="2" />
            </svg>
            {name}
          </span>
        ))}
        <span>
          <span className="swatch-training" /> training range
        </span>
      </div>

      {error && error.key === key && <p className="error">Sweep unavailable: {error.message}</p>}

      <div ref={wrapRef} className={`chart-wrap${shown && !current ? ' stale' : ''}`} data-testid="sweep">
        <svg
          width={width}
          height={HEIGHT}
          role="img"
          aria-label={`Predicted PE (MW) as ${feature} varies from ${label(lo)} to ${label(hi)} ${info.units[feature]}, for ${models.join(', ')}`}
          onPointerMove={(e) => {
            const box = e.currentTarget.getBoundingClientRect()
            const v = lo + ((e.clientX - box.left - m.left) / w) * (hi - lo)
            setHover(v >= lo && v <= hi ? v : null)
          }}
          onPointerLeave={() => setHover(null)}
        >
          <rect
            x={sx(Math.max(train.min, lo))}
            y={m.top}
            width={sx(Math.min(train.max, hi)) - sx(Math.max(train.min, lo))}
            height={h}
            className="training-band"
          />
          {niceTicks(ylo, yhi, 5).map((t) => (
            <g key={`y${t}`}>
              <line x1={m.left} x2={m.left + w} y1={sy(t)} y2={sy(t)} className="grid" />
              <text x={m.left - 8} y={sy(t)} className="tick" textAnchor="end" dominantBaseline="middle">
                {label(t)}
              </text>
            </g>
          ))}
          {niceTicks(lo, hi, narrow ? 4 : 7).map((t) => (
            <text key={`x${t}`} x={sx(t)} y={m.top + h + 18} className="tick" textAnchor="middle">
              {label(t)}
            </text>
          ))}
          <line x1={m.left} x2={m.left + w} y1={m.top + h} y2={m.top + h} className="axis" />
          <text x={m.left + w / 2} y={HEIGHT - 4} className="axis-title" textAnchor="middle">
            {feature} ({info.units[feature]})
          </text>
          <text x={12} y={m.top + h / 2} className="axis-title" textAnchor="middle" transform={`rotate(-90 12 ${m.top + h / 2})`}>
            PE (MW)
          </text>
          {inputs && inputs[feature] >= lo && inputs[feature] <= hi && (
            <line x1={sx(inputs[feature])} x2={sx(inputs[feature])} y1={m.top} y2={m.top + h} className="current" />
          )}
          {shown &&
            models.map((name) => (
              <g key={name}>
                <path d={path(shown.x, shown.y[name])} className="halo" />
                <path d={path(shown.x, shown.y[name])} fill="none" stroke={SERIES[name]} strokeWidth="2" />
              </g>
            ))}
          {!narrow &&
            ends.map((e) => (
              <text key={e.name} x={m.left + w + 8} y={e.y} className="direct-label" dominantBaseline="middle">
                {e.name}
              </text>
            ))}
          {shown && hx !== null && hoverIndex !== null && (
            <g>
              <line x1={sx(hx)} x2={sx(hx)} y1={m.top} y2={m.top + h} className="crosshair" />
              {models.map((name) => (
                <circle key={name} cx={sx(hx)} cy={sy(shown.y[name][hoverIndex])} r="4" fill={SERIES[name]} className="dot" />
              ))}
            </g>
          )}
        </svg>
        {shown && hx !== null && hoverIndex !== null && (
          <div
            className="tooltip"
            style={
              sx(hx) > width / 2  // keep the tooltip inside the chart: left of the crosshair on the right half
                ? { left: sx(hx) - 12, top: m.top, transform: 'translateX(-100%)' }
                : { left: sx(hx) + 12, top: m.top }
            }
            role="status"
          >
            <strong>
              {feature} = {hx.toFixed(2)} {info.units[feature]}
            </strong>
            {outsideTraining && <div className="tooltip-warn">outside the training range</div>}
            {models.map((name) => (
              <div key={name} className="tooltip-row">
                <svg width="10" height="10">
                  <circle cx="5" cy="5" r="4" fill={SERIES[name]} />
                </svg>
                <span>{name}</span>
                <span className="num">{shown.y[name][hoverIndex].toFixed(2)} MW</span>
              </div>
            ))}
          </div>
        )}
      </div>
      <p className="muted small" data-testid="sweep-timing">
        {N_POINTS} points × {models.length} models through <code>/predict/batch</code>; other inputs as above
        <span ref={timingRef} />
        . Shaded: the training range; dashed: the current value.
      </p>
    </div>
  )
}
