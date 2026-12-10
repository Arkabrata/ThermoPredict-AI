// Screenshots of the live dashboard for the README, in light and dark themes.
//
// Uses the Chrome already installed on this machine through playwright-core
// (which downloads no browser of its own). Install it anywhere, then run:
//   npm install --prefix /tmp/pw playwright-core@1.65.2
//   NODE_PATH=/tmp/pw/node_modules node docs/assets/take_screenshots.cjs
//
// Writes docs/assets/screenshots/{predict,leaderboard}-{light,dark}.png.
const path = require('path')
const { chromium } = require('playwright-core')

const URL = process.env.DASHBOARD_URL || 'https://thermopredict-dashboard.vercel.app'
const OUT = path.join(__dirname, 'screenshots')

async function shoot(colorScheme) {
  const browser = await chromium.launch({ channel: 'chrome' })
  const page = await browser.newPage({ viewport: { width: 1100, height: 900 }, deviceScaleFactor: 2, colorScheme })
  await page.goto(URL, { waitUntil: 'networkidle' })
  await page.getByTestId('health-ok').waitFor({ timeout: 60000 })
  await page.locator('.leaderboard tbody tr').nth(7).waitFor()

  // An hour outside the training data, so the panel shows its warning.
  await page.getByTestId('input-AT').fill('45')
  await page.getByTestId('input-RH').fill('15')
  await page.getByTestId('oor-warning').waitFor()
  await page.waitForFunction(() => /updated in \d+ ms/.test(document.querySelector('[data-testid=sweep-timing]')?.textContent || ''))
  await page.evaluate(() => document.activeElement && document.activeElement.blur()) // no focus ring
  await page.waitForTimeout(400)

  await page.locator('section[aria-labelledby=predict-title]').screenshot({ path: path.join(OUT, `predict-${colorScheme}.png`) })
  await page.locator('section[aria-labelledby=leaderboard-title]').screenshot({ path: path.join(OUT, `leaderboard-${colorScheme}.png`) })
  await browser.close()
  console.log(`saved ${colorScheme} screenshots`)
}

;(async () => {
  require('fs').mkdirSync(OUT, { recursive: true })
  for (const scheme of ['light', 'dark']) await shoot(scheme)
})().catch((err) => {
  console.error(err)
  process.exit(1)
})
