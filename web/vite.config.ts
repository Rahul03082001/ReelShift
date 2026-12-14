import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// In development, the API runs separately (`make serve`); Vite proxies to it so the
// session cookie stays same-origin. In production FastAPI serves the built files itself.
export default defineConfig({
  plugins: [react()],
  server: {
    proxy: {
      "/v1": "http://127.0.0.1:8765",
      "/health": "http://127.0.0.1:8765",
    },
  },
});
