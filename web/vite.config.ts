/// <reference types="vitest/config" />

import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

export default defineConfig(({ mode }) => ({
  plugins: [react()],
  server: {
    proxy: {
      "/api": "http://127.0.0.1:8000",
    },
  },
  test: {
    environment: "jsdom",
    setupFiles: "./vitest.setup.ts",
  },
  resolve: {
    alias:
      mode === "test"
        ? {
            "maplibre-gl": new URL(
              "./src/test/maplibre-gl-stub.ts",
              import.meta.url,
            ).pathname,
          }
        : undefined,
  },
}));
