import { useEffect, useState } from 'react'
import { API_BASE, getJson, type Experiments, type Health, type ModelsInfo } from './api'
import Leaderboard from './Leaderboard'
import PredictionPanel from './PredictionPanel'

type Load<T> = { state: 'loading' } | { state: 'ok'; data: T } | { state: 'error'; message: string }

function useApi<T>(path: string): Load<T> {
  const [result, setResult] = useState<Load<T>>({ state: 'loading' })
  useEffect(() => {
    getJson<T>(path)
      .then((data) => setResult({ state: 'ok', data }))
      .catch((err: unknown) => {
        const message = err instanceof Error ? `${err.name}: ${err.message}` : String(err)
        console.error(`GET ${path} failed:`, message)
        setResult({ state: 'error', message })
      })
  }, [path])
  return result
}

export default function App() {
  const health = useApi<Health>('/health')
  const models = useApi<ModelsInfo>('/models')
  const experiments = useApi<Experiments>('/experiments')

  return (
    <main>
      <h1>ThermoPredict-AI</h1>
      <p className="muted">
        Net electrical output of a combined cycle power plant. API: <code>{API_BASE}</code>
      </p>

      <section className="card" aria-labelledby="health-title">
        <h2 id="health-title">API status</h2>
        {health.state === 'loading' && <p>Connecting…</p>}
        {health.state === 'error' && (
          <p className="error" role="alert" data-testid="health-error">
            Cannot reach the API: {health.message}
          </p>
        )}
        {health.state === 'ok' && (
          <p data-testid="health-ok">
            <span className="ok">● {health.data.status}</span> — models{' '}
            {health.data.models.join(', ')}; artefacts built {health.data.artefacts_created_utc} from
            commit <code>{health.data.artefacts_git_commit}</code>
          </p>
        )}
      </section>

      <section className="card" aria-labelledby="predict-title">
        <h2 id="predict-title">Predict the plant's output</h2>
        {models.state === 'loading' && <p>Loading…</p>}
        {models.state === 'error' && <p className="error">Not available: {models.message}</p>}
        {models.state === 'ok' && <PredictionPanel info={models.data} />}
      </section>

      <section className="card" aria-labelledby="models-title">
        <h2 id="models-title">Served models</h2>
        {models.state === 'loading' && <p>Loading…</p>}
        {models.state === 'error' && <p className="error">Not available: {models.message}</p>}
        {models.state === 'ok' && (
          <table>
            <thead>
              <tr>
                <th>Model</th>
                <th className="num">CV RMSE (MW)</th>
                <th className="num">Val RMSE (MW)</th>
                <th className="num">Val MAE (MW)</th>
                <th className="num">Val R²</th>
                <th>Experiment</th>
              </tr>
            </thead>
            <tbody>
              {Object.entries(models.data.models).map(([name, m]) => (
                <tr key={name}>
                  <td title={m.description}>{name}</td>
                  <td className="num">{m.cv_rmse.toFixed(3)}</td>
                  <td className="num">{m.validation.rmse.toFixed(3)}</td>
                  <td className="num">{m.validation.mae.toFixed(3)}</td>
                  <td className="num">{m.validation.r2.toFixed(4)}</td>
                  <td>{m.experiment}</td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </section>

      <section className="card" aria-labelledby="leaderboard-title">
        <h2 id="leaderboard-title">Leaderboard: every model compared (Phases 2–4)</h2>
        {experiments.state === 'loading' && <p>Loading…</p>}
        {experiments.state === 'error' && <p className="error">Not available: {experiments.message}</p>}
        {experiments.state === 'ok' && <Leaderboard board={experiments.data} />}
      </section>
    </main>
  )
}
