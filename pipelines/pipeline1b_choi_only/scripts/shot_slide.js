// Chụp một slide của deck HTML: node scripts/shot_slide.js <html> <số slide> <out.png>
const { chromium } = require(process.env.HOME + '/.npm/_npx/e41f203b7505f1fb/node_modules/playwright-core');
const path = require('path');
(async () => {
  const [html, n, out] = process.argv.slice(2);
  const b = await chromium.launch({ executablePath: process.env.HOME + '/.cache/ms-playwright/chromium-1243/chrome-linux64/chrome' });
  const p = await b.newPage({ viewport: { width: 1920, height: 1080 } });
  await p.goto('file://' + path.resolve(html) + '#' + n);
  await p.waitForTimeout(1500);
  await p.screenshot({ path: out });
  await b.close();
})();
