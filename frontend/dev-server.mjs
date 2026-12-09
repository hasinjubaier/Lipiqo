import http from "node:http";
import fs from "node:fs/promises";
import path from "node:path";
import { fileURLToPath } from "node:url";

const HOST = "127.0.0.1";
const rawPort = process.env.FRONTEND_PORT || "3000";
const PORT = Number(rawPort);

if (!Number.isInteger(PORT) || PORT < 1 || PORT > 65535) {
  console.error(`Invalid FRONTEND_PORT value: ${rawPort}`);
  process.exit(1);
}

const frontendRoot = path.dirname(fileURLToPath(import.meta.url));

const MIME_TYPES = {
  ".html": "text/html; charset=utf-8",
  ".css": "text/css; charset=utf-8",
  ".js": "text/javascript; charset=utf-8",
  ".mjs": "text/javascript; charset=utf-8",
  ".svg": "image/svg+xml",
  ".png": "image/png",
  ".json": "application/json; charset=utf-8",
  ".txt": "text/plain; charset=utf-8",
  ".ico": "image/x-icon",
};

function sendResponse(res, statusCode, contentType, body, sendBody = true) {
  res.writeHead(statusCode, {
    "Content-Type": contentType,
    "Cache-Control": "no-store",
  });
  res.end(sendBody ? body : undefined);
}

const server = http.createServer(async (req, res) => {
  const method = req.method || "GET";
  if (method !== "GET" && method !== "HEAD") {
    sendResponse(res, 405, "text/plain; charset=utf-8", "Method Not Allowed", method !== "HEAD");
    return;
  }

  let pathname;
  try {
    const parsedUrl = new URL(req.url || "/", `http://${HOST}:${PORT}`);
    pathname = decodeURIComponent(parsedUrl.pathname);
  } catch {
    sendResponse(res, 400, "text/plain; charset=utf-8", "Bad Request", method !== "HEAD");
    return;
  }

  const relativePath = pathname === "/" ? "index.html" : pathname.replace(/^\/+/, "");
  const resolvedPath = path.resolve(frontendRoot, relativePath);

  if (resolvedPath !== frontendRoot && !resolvedPath.startsWith(frontendRoot + path.sep)) {
    sendResponse(res, 403, "text/plain; charset=utf-8", "Forbidden", method !== "HEAD");
    return;
  }

  let targetPath = resolvedPath;
  try {
    let stat = await fs.stat(targetPath);
    if (stat.isDirectory()) {
      targetPath = path.join(targetPath, "index.html");
      stat = await fs.stat(targetPath);
    }
    if (!stat.isFile()) {
      sendResponse(res, 404, "text/plain; charset=utf-8", "Not Found", method !== "HEAD");
      return;
    }

    const ext = path.extname(targetPath).toLowerCase();
    const mimeType = MIME_TYPES[ext] || "application/octet-stream";
    const data = method === "HEAD" ? null : await fs.readFile(targetPath);
    sendResponse(res, 200, mimeType, data || undefined, method !== "HEAD");
  } catch {
    sendResponse(res, 404, "text/plain; charset=utf-8", "Not Found", method !== "HEAD");
  }
});

server.on("error", (err) => {
  console.error(`Frontend server error on http://${HOST}:${PORT}: ${err.message}`);
  process.exit(1);
});

server.listen(PORT, HOST, () => {
  console.log(`Frontend running at http://${HOST}:${PORT}`);
});

function shutdown() {
  server.close(() => {
    process.exit(0);
  });
}

process.on("SIGINT", shutdown);
process.on("SIGTERM", shutdown);
