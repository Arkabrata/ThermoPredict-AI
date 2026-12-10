# ThermoPredict-AI dashboard (Phase 6)

React 19 + TypeScript + Vite. It's a pure client of the ThermoPredict API: every number it shows comes from the API, and it contains no data files.

```bash
npm install
npm run dev        # http://localhost:5173 (the API must be running on http://127.0.0.1:8000)
npm run build      # type-check and build into dist/
```

Start the API from the project root first:

```bash
uvicorn thermopredict.api:app --app-dir src
```

To use another API address, set `VITE_API_URL` (for example `VITE_API_URL=http://127.0.0.1:9000 npm run dev`), and allow the dashboard's origin on the API with `THERMOPREDICT_CORS_ORIGINS`.
