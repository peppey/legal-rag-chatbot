import { fileURLToPath, URL } from "node:url";
import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

export default defineConfig({
  plugins: [
    react(),
    {
      name: "demo-only",
      enforce: "pre",
      transform(code, id) {
        if (id.endsWith("/src/styles.css")) {
          return code.replace(/^\s*@import url\("https:\/\/fonts\.googleapis\.com\/[^"]+"\);\s*/, "");
        }
      },
      configureServer(server) {
        server.middlewares.use((req, res, next) => {
          if (req.url?.split("?")[0].startsWith("/api/") || req.url?.split("?")[0] === "/api") {
            res.statusCode = 404;
            res.end("No API in synthetic demo");
          } else {
            if (req.url === "/") req.url = "/demo.html";
            next();
          }
        });
      }
    }
  ],
  resolve: {
    alias: [{
      find: /^\.\/api$/,
      replacement: fileURLToPath(new URL("./src/demoApi.ts", import.meta.url))
    }]
  },
  server: { host: "127.0.0.1", port: 5175, strictPort: true, open: "/demo.html" }
});
