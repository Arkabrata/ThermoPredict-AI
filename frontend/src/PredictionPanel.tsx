import { useEffect, useMemo, useState } from 'react'
import SweepChart from './SweepChart'
import {
  ApiError,
  postJson,
  type FieldError,
  type Inputs,
  type ModelName,
  type ModelsResponse,
  type PredictResponse,
} from './api'

const FEATURES = ['AT', 'V', 'AP', 'RH'] as const
type Feature = (typeof FEATURES)[number]

const LABELS: Record<Feature, string> = {
  AT: 'Ambient temperature',
  V: 'Exhaust vacuum',
  AP: 'Ambient pressure',
  RH: 'Relative humidity',
}

const round = (x: number, digits = 2) => Number(x.toFixed(digits))

/** A finished request, tagged with the inputs (`key`) it was made for. */
type Settled = (
  | { state: 'ok'; predictions: PredictResponse[] }
  | { state: 'invalid'; fields: FieldError[] }
  | { state: 'error'; message: string }
) & { key: string }

/**
 * Inputs → one prediction per served model. The out-of-range warning is the API's
 * own flag, displayed as received and never recomputed here (prediction T3).
 */
export default function PredictionPanel({ info }: { info: ModelsResponse }) {
  const range = info.training_range
  // Object.keys always returns string[]; the API declares these keys as model names.
  const models = useMemo(() => Object.keys(info.models) as ModelName[], [info.models])
  // Start in the middle of the training range for every input.
  const [text, setText] = useState<Record<Feature, string>>(
    () =>
      Object.fromEntries(
        FEATURES.map((f) => [f, String(round((range[f].min + range[f].max) / 2))]),
      ) as Record<Feature, string>,
  )
  const [settled, setSettled] = useState<Settled | null>(null)

  const parsed: Inputs = { AT: Number(text.AT), V: Number(text.V), AP: Number(text.AP), RH: Number(text.RH) }
  const notNumbers = FEATURES.filter((f) => text[f].trim() === '' || !Number.isFinite(parsed[f]))
  const requestKey = notNumbers.length ? '' : JSON.stringify(parsed)

  useEffect(() => {
    if (!requestKey) return
    const inputs = JSON.parse(requestKey) as Inputs
    const controller = new AbortController()
    const timer = setTimeout(() => {
      Promise.all(models.map((model) => postJson('/predict', { ...inputs, model }, controller.signal)))
        .then((predictions) => setSettled({ state: 'ok', predictions, key: requestKey }))
        .catch((err: unknown) => {
          if (err instanceof DOMException && err.name === 'AbortError') return // superseded
          if (err instanceof ApiError && err.status === 422)
            setSettled({ state: 'invalid', fields: err.fields, key: requestKey })
          else setSettled({ state: 'error', message: err instanceof Error ? err.message : String(err), key: requestKey })
        })
    }, 150)
    return () => {
      clearTimeout(timer)
      controller.abort()
    }
  }, [requestKey, models])

  // Only a result for the inputs now on screen counts. While a newer request is pending,
  // the last predictions stay visible but dimmed (no flicker while dragging a slider);
  // errors from older inputs are never shown, and nothing is shown while a box isn't a number.
  const current = settled !== null && settled.key === requestKey ? settled : null
  const pending = requestKey !== '' && current === null
  const shown =
    current?.state === 'ok' ? current : pending && settled?.state === 'ok' ? settled : null
  // The warning always belongs to the predictions shown: the API's own flag for those inputs.
  // It depends only on the inputs, so every model's response carries the same one.
  const flags = shown ? shown.predictions[0].out_of_range : []
  const flagged = new Set(flags.map((o) => o.feature))
  const invalid = new Map(current?.state === 'invalid' ? current.fields.map((e) => [e.field, e.message]) : [])

  return (
    <div className="predict">
      <div className="inputs">
        {FEATURES.map((f) => {
          const { min, max } = range[f]
          const pad = 0.15 * (max - min)
          const accepted = info.accepted_range[f]          // the slider never offers a value the API rejects
          const sliderMin = Math.max(round(min - pad), accepted.min)
          const sliderMax = Math.min(round(max + pad), accepted.max)
          return (
            <div key={f} className={`input-row${flagged.has(f) ? ' outside' : ''}`}>
              <label htmlFor={`in-${f}`}>
                <strong>{f}</strong> {LABELS[f]} ({info.units[f]})
              </label>
              <input
                type="range"
                aria-label={`${f} slider`}
                min={sliderMin}
                max={sliderMax}
                step="any"
                value={Number.isFinite(parsed[f]) ? parsed[f] : min}
                onChange={(e) => setText({ ...text, [f]: String(round(Number(e.target.value))) })}
              />
              <input
                id={`in-${f}`}
                data-testid={`input-${f}`}
                type="number"
                step="any"
                value={text[f]}
                onChange={(e) => setText({ ...text, [f]: e.target.value })}
              />
              <span className="muted small">
                training {min}–{max}
              </span>
              {notNumbers.includes(f) && <span className="error small">Enter a number</span>}
              {invalid.has(f) && <span className="error small">{invalid.get(f)}</span>}
            </div>
          )
        })}
      </div>

      {flags.length > 0 && (
        <div className={`warning${shown !== current ? " stale" : ""}`} role="alert" data-testid="oor-warning">
          <strong>Outside the training range.</strong> These predictions are extrapolations; the models
          disagree most here, and none of them is reliable:
          <ul>
            {flags.map((o) => (
              <li key={o.feature} data-feature={o.feature}>
                {o.feature} = {o.value} {info.units[o.feature]} (training {o.training_min}–{o.training_max})
              </li>
            ))}
          </ul>
        </div>
      )}

      {current?.state === 'invalid' && (
        <p className="error" role="alert" data-testid="invalid">
          The API rejected these inputs: {current.fields.map((e) => `${e.field}: ${e.message}`).join('; ')}
        </p>
      )}
      {current?.state === 'error' && <p className="error">Prediction failed: {current.message}</p>}

      <div className={`results${shown && shown !== current ? ' stale' : ''}`} data-testid="results">
        {models.map((name, i) => {
          const p = shown?.predictions[i]
          return (
            <div key={name} className="result" data-model={name}>
              <div className="muted small">{name}</div>
              <div className="pe" data-testid={`pe-${name}`} data-value={p ? p.PE_MW : ''}>
                {p ? p.PE_MW.toFixed(2) : '—'} <span className="small">MW</span>
              </div>
              <div className="muted small">CV RMSE {info.models[name].cv_rmse.toFixed(2)} MW (inside the training range)</div>
            </div>
          )
        })}
      </div>
      <SweepChart info={info} models={models} inputs={requestKey ? parsed : null} />
    </div>
  )
}
