/// <reference types="vitest/config" />
import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// Static build: relative base so the dist/ folder works from any path on a static host.
export default defineConfig({
  base: "./",
  plugins: [react()],
  build: { sourcemap: false, target: "es2022" },
  test: {
    include: ["test/**/*.test.ts", "test/**/*.test.tsx"],
    environment: "node",
  },
});
