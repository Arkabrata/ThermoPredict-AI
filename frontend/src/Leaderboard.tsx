import type { Experiments } from './api'

const fmt = (x: number | null, digits = 3) => (x === null ? '—' : x.toFixed(digits))

/** Every model compared in Phases 2–4, best cross-validated RMSE first. Bars start at zero. */
export default function Leaderboard({ board }: { board: Experiments }) {
  const scale = Math.max(...board.models.map((m) => m.cv_rmse))
  return (
    <>
      <table className="leaderboard">
        <thead>
          <tr>
            <th>#</th>
            <th>Model</th>
            <th className="bar-col">CV RMSE (MW)</th>
            <th className="num">Val RMSE</th>
            <th className="num">Val MAE</th>
            <th className="num">Val R²</th>
            <th>Log</th>
          </tr>
        </thead>
        <tbody>
          {board.models.map((m, i) => (
            <tr key={m.name} className={m.served_as ? 'served' : undefined}>
              <td className="num muted">{i + 1}</td>
              <td>
                {m.name}
                {m.served_as && <span className="badge" title={`Served as "${m.served_as}"`}>served</span>}
                <div className="muted small">
                  {m.family} · Phase {m.phase}
                </div>
              </td>
              <td className="bar-col">
                <div className="bar-row">
                  <div className="bar-track">
                    <div className="bar" style={{ width: `${(100 * m.cv_rmse) / scale}%` }} />
                  </div>
                  <span className="num bar-value">{fmt(m.cv_rmse)}</span>
                </div>
              </td>
              <td className="num">{fmt(m.val_rmse)}</td>
              <td className="num">{fmt(m.val_mae)}</td>
              <td className="num">{fmt(m.val_r2)}</td>
              <td className="muted">{m.experiment}</td>
            </tr>
          ))}
        </tbody>
      </table>
      <p className="muted small">
        Lower is better. {board.cv}; validation on {board.validation_rows.toLocaleString('en')} rows. For
        scale, the {board.baseline.name.toLowerCase()} scores {fmt(board.baseline.val_rmse)} MW on validation (
        {board.baseline.experiment}). Test set used: {board.test_set_used ? 'yes' : 'no'} (reserved for the
        final report). Source: {board.source}.
      </p>
    </>
  )
}
