import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
export default defineConfig({
  plugins: [
    react(),
    {
      name: "local-file-help",
      apply: "build",
      transformIndexHtml(html) {
        // Keep the built entry dormant on file:// as well as the source entry.
        return html.replace(
          /<script type="module" crossorigin src="([^"]+)"><\/script>/,
          `<script type="module">if (location.protocol !== 'file:') import("$1")</script>`,
        );
      },
    },
  ],
  server: {
    host: "127.0.0.1",
    proxy: Object.fromEntries(
      ["/api", "/docs", "/openapi.json"].map((path) => [
        path,
        "http://127.0.0.1:8000",
      ]),
    ),
  },
});
