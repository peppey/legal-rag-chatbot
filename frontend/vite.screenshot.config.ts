import { fileURLToPath, URL } from "node:url";
import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

export default defineConfig({
  plugins: [react()],
  resolve: {
    alias: [
      {
        find: /^\.\/api$/,
        replacement: fileURLToPath(
          new URL("./src/screenshotApi.ts", import.meta.url)
        )
      }
    ]
  },
  server: {
    host: "127.0.0.1",
    port: 5174,
    strictPort: true
  }
});
