import { defineConfig } from "vite";

export default defineConfig({
  build: { rollupOptions: { output: { manualChunks: { charts: ["lightweight-charts"] } } } },
  server: {
    port: 5173,
    proxy: {
      "/api": { target: "http://127.0.0.1:8765", ws: true },
    },
  },
});
