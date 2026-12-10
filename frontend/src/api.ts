// The only place the dashboard talks to the outside world: the ThermoPredict API.
// Every number the dashboard shows comes from here (prediction T6).

export const API_BASE: string = import.meta.env.VITE_API_URL ?? 'http://127.0.0.1:8000'

export async function getJson<T>(path: string): Promise<T> {
  const response = await fetch(`${API_BASE}${path}`)
  if (!response.ok) {
    throw new Error(`${path}: HTTP ${response.status}`)
  }
  return (await response.json()) as T
}

/** One problem with a request, as the API's 422 response describes it. */
export interface FieldError {
  field: string
  message: string
}

/** The API answered, but refused the request; `fields` says why, per input. */
export class ApiError extends Error {
  status: number
  fields: FieldError[]
  constructor(status: number, fields: FieldError[]) {
    super(fields.length ? fields.map((f) => `${f.field}: ${f.message}`).join('; ') : `HTTP ${status}`)
    this.name = 'ApiError'
    this.status = status
    this.fields = fields
  }
}

export async function postJson<T>(path: string, body: unknown, signal?: AbortSignal): Promise<T> {
  const response = await fetch(`${API_BASE}${path}`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
    signal,
  })
  if (!response.ok) {
    let fields: FieldError[] = []
    try {
      const detail = (await response.json()).detail
      if (Array.isArray(detail)) {
        fields = detail.map((d: { loc: (string | number)[]; msg: string }) => ({
          field: d.loc.slice(1).join('.') || 'body',
          message: d.msg,
        }))
      }
    } catch {
      // not JSON: keep the status only
    }
    throw new ApiError(response.status, fields)
  }
  return (await response.json()) as T
}

// Hand-written for now; Step 6.x replaces these with types generated from the
// API's OpenAPI schema (prediction T4).
export interface Health {
  status: string
  models: string[]
  artefacts_created_utc: string
  artefacts_git_commit: string
}

export interface ServedModel {
  description: string
  experiment: string
  cv_rmse: number
  validation: { rmse: number; mae: number; r2: number }
}

export interface Range {
  min: number
  max: number
}

export interface ModelsInfo {
  features: string[]
  units: Record<string, string>
  training_rows: number
  training_range: Record<string, Range>
  models: Record<string, ServedModel>
}

export type Inputs = Record<'AT' | 'V' | 'AP' | 'RH', number>

export interface OutOfRange {
  feature: string
  value: number
  training_min: number
  training_max: number
}

export interface Prediction {
  model: string
  PE_MW: number
  inputs: Inputs
  in_training_range: boolean
  out_of_range: OutOfRange[]
}

export interface Experiment {
  name: string
  family: 'linear' | 'kernel' | 'neural network' | 'tree ensemble'
  phase: number
  experiment: string
  cv_rmse: number
  val_rmse: number
  val_mae: number | null
  val_r2: number | null
  served_as: string | null
}

export interface Experiments {
  source: string
  cv: string
  validation_rows: number
  test_set_used: false
  baseline: { name: string; experiment: string; val_rmse: number; val_mae: number }
  models: Experiment[]
}
