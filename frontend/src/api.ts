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

export interface ModelsInfo {
  features: string[]
  units: Record<string, string>
  training_rows: number
  models: Record<string, ServedModel>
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
