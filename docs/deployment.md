# Deploying ThermoPredict-AI on Vercel

## Live deployment (2026-12-10)

| | Address |
|---|---|
| Dashboard | https://thermopredict-dashboard.vercel.app |
| API | https://thermopredict-api.vercel.app (interactive docs at `/docs`) |

Deployed from this machine with the Vercel CLI (68.9.0) into two projects, `thermopredict-api` and `thermopredict-dashboard`. Checked after deploying: every endpoint answers and rejects bad input; CORS admits only the dashboard; on all 1,435 validation hours the live API's predictions equal the local serving code's (linear and XGBoost bit-identical, network average within 1.7 × 10⁻¹³ MW) and reproduce the logged validation scores; the live dashboard loads with no console errors and shows the out-of-range warning as locally. A single prediction over the internet takes about 0.5 s.

**The projects are not connected to GitHub** (Vercel's GitHub app had no access to the repository when they were created), so pushing does not redeploy. To redeploy after a change, run `vercel deploy --prod` from the repository root (API) or from `frontend/` (dashboard), or connect the repository in each project's settings.

**What gets uploaded.** `.vercelignore` (repository root) limits the API's upload to the 11 files the image needs; `frontend/.vercelignore` keeps `node_modules`, builds and local secrets out of the dashboard's. Ignore files can't re-include anything inside an excluded folder, so the root file names what to leave out instead of starting from "exclude everything" (the first attempt did, uploaded only 3 files, and failed). The uploaded source was checked through the Vercel API: exactly those 11 files, no data.


The project deploys as **two Vercel projects from the same GitHub repository**:

| Vercel project | Root directory | What Vercel builds | Needs the environment variable |
|---|---|---|---|
| **API** (e.g. `thermopredict-api`) | the repository root | the container image in `Dockerfile.vercel` | `THERMOPREDICT_CORS_ORIGINS` = the dashboard's URL |
| **Dashboard** (e.g. `thermopredict-dashboard`) | `frontend` | the Vite app (`frontend/vercel.json`) | `VITE_API_URL` = the API's URL |

Each needs the other's address, so the order below matters: deploy the API, then the dashboard, then tell the API which dashboard to trust.

## What's in each deployment

- **The API image** contains only the serving package (`src/thermopredict/`) and the four model files in `artifacts/`, installed from `requirements-serve.txt` (FastAPI, Pydantic, uvicorn, NumPy and the CPU-only build of XGBoost). It contains **no data files and no research code**, so the API cannot read the test set in the cloud either. The image is about 126 MB.
- **The dashboard** is a static site; every number it shows comes from the API.

Both were tested locally before this guide was written: the image was built for `linux/amd64` (Vercel's platform) and served every endpoint, enforced CORS from its environment variable, followed `PORT`, and reproduced the logged validation scores. XGBoost's predictions were bit-identical to the local serving code; the linear model and network average differed by at most 1.7 × 10⁻¹³ MW (x86 vs ARM floating-point order). The deployment on Vercel itself has **not** been tested.

## Before you start

- A Vercel account, signed in to GitHub with access to this repository.
- The repository pushed to GitHub, including `Dockerfile.vercel`, `requirements-serve.txt`, `frontend/vercel.json` and the four files in `artifacts/`.

## Steps (Vercel website)

### 1. Deploy the API

1. On vercel.com, **Add New → Project**, and import this repository.
2. **Root Directory:** leave it as the repository root. Vercel detects `Dockerfile.vercel` and builds the container image.
3. Deploy. Note the address it gives you, for example `https://thermopredict-api.vercel.app`.
4. Check it: open `<API address>/health` (should show `"status": "ok"`) and `<API address>/docs` (the interactive API page).

### 2. Deploy the dashboard

1. **Add New → Project** again, importing the **same** repository.
2. **Root Directory:** `frontend`. Vercel detects Vite.
3. **Environment Variables:** add `VITE_API_URL` = the API address from step 1, with no trailing slash.
4. Deploy, and note the dashboard's address, for example `https://thermopredict-dashboard.vercel.app`.

At this point the dashboard loads but shows "Cannot reach the API": the API doesn't trust it yet (CORS). That's expected.

### 3. Let the API accept the dashboard

1. In the **API** project: **Settings → Environment Variables**, add `THERMOPREDICT_CORS_ORIGINS` = the dashboard address from step 2 (no trailing slash). To allow several addresses, separate them with commas.
2. **Redeploy** the API (environment variables only take effect in a new deployment).
3. Open the dashboard. The status should show **● ok**, and the prediction panel and charts should work.

## Steps (command line, alternative)

```bash
npm install --global vercel
```

```bash
vercel login
```

From the repository root, create and deploy the API project (`vercel` asks a few questions the first time; keep the root directory):

```bash
vercel --prod
```

Then the dashboard, from `frontend/`, with the API address:

```bash
cd frontend && vercel env add VITE_API_URL production && vercel --prod
```

And the CORS setting on the API, from the repository root, followed by a redeploy:

```bash
vercel env add THERMOPREDICT_CORS_ORIGINS production && vercel --prod
```

## Good to know

- **It will be public.** Anyone with the API's address can call it; it has no authentication or rate limiting. That's fine for a demonstration, but it isn't a production service (see section 9 of the report).
- **Preview deployments get different addresses.** A preview of the dashboard won't be in `THERMOPREDICT_CORS_ORIGINS`, so it can't reach the API unless you add its address too.
- **Changing `VITE_API_URL` needs a rebuild** of the dashboard: it's read when the site is built, not when it runs. A build without it shows "This build has no API address" instead of failing silently.
- **Changing the models:** retrain with `python scripts/train_final_models.py`, run `python -m pytest`, commit the four files in `artifacts/`, and push; Vercel rebuilds the image.
- **If container images aren't available** on your Vercel plan, the same `Dockerfile.vercel` runs on any container host (Render, Railway, Fly.io, Google Cloud Run); keep the dashboard on Vercel and set `VITE_API_URL` to that host's address.
- **Cold starts:** after a few minutes without traffic, the API scales to zero, so the first request afterwards takes a few seconds longer.
