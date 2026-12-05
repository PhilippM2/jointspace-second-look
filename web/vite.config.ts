import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// Built into the Python package; the dashboard server serves it at / (the classic page stays at /classic).
export default defineConfig({
  plugins: [react()],
  base: "/",
  build: { outDir: "../src/secondlook/dash/web_dist", emptyOutDir: true, chunkSizeWarningLimit: 1500 },
  server: {
    proxy: {
      "/api": "http://127.0.0.1:8050", "/ws": { target: "ws://127.0.0.1:8050", ws: true },
      "/frame": "http://127.0.0.1:8050", "/media": "http://127.0.0.1:8050",
    },
  },
});
