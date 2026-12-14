import { defineConfig, devices } from "@playwright/test";
import { tmpdir } from "node:os";
import { join } from "node:path";

// Runs the real API + built UI on the fictional fixture with a throwaway session database.
// `make e2e` builds the UI first. No MovieLens data and no network access are needed.
const PORT = Number(process.env.E2E_PORT ?? 8799);
const DB = join(tmpdir(), `reelshift-e2e-${process.pid}-${Date.now()}.sqlite3`);

export default defineConfig({
  testDir: "e2e",
  timeout: 30_000,
  retries: 0,
  workers: 1,
  reporter: [["list"]],
  use: {
    baseURL: `http://127.0.0.1:${PORT}`,
    trace: "retain-on-failure",
  },
  projects: [
    { name: "desktop", use: { ...devices["Desktop Chrome"] }, grepInvert: /@mobile|@screenshot/ },
    { name: "mobile", use: { ...devices["Pixel 7"] }, grep: /@mobile/ },
    // Only `make screenshot` runs this one (`--project=screenshot`).
    {
      name: "screenshot",
      use: { ...devices["Desktop Chrome"], viewport: { width: 1280, height: 860 } },
      grep: /@screenshot/,
    },
  ],
  webServer: {
    command: `../.venv/bin/python -m reelshift serve --data fixture --port ${PORT} --db "${DB}"`,
    url: `http://127.0.0.1:${PORT}/health/ready`,
    reuseExistingServer: false,
    timeout: 120_000,
  },
});
