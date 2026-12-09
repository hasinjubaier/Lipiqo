import { spawn } from "node:child_process";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const scriptsDir = path.dirname(fileURLToPath(import.meta.url));
const repoRoot = path.dirname(scriptsDir);
const backendOnly = process.argv.includes("--backend-only");

function resolvePythonExecutable() {
  const candidates = [
    path.join(repoRoot, ".venv", "Scripts", "python.exe"),
    path.join(repoRoot, ".venv", "bin", "python"),
  ];
  for (const candidate of candidates) {
    if (fs.existsSync(candidate)) {
      return candidate;
    }
  }
  return "python";
}

function attachPrefixedStream(stream, prefix, outputStream) {
  if (!stream) {
    return;
  }
  let buffer = "";
  stream.setEncoding("utf8");
  stream.on("data", (chunk) => {
    buffer += chunk;
    const lines = buffer.split(/\r?\n/);
    buffer = lines.pop() ?? "";
    for (const line of lines) {
      outputStream.write(`${prefix} ${line}\n`);
    }
  });
  stream.on("end", () => {
    if (buffer.length > 0) {
      outputStream.write(`${prefix} ${buffer}\n`);
      buffer = "";
    }
  });
}

const pythonBin = resolvePythonExecutable();
const children = [];
let shuttingDown = false;

console.log("========================================");
console.log("Lipiqo Development Launcher");
if (!backendOnly) {
  console.log("Frontend: http://127.0.0.1:3000");
}
console.log("Backend:  http://127.0.0.1:8000");
console.log("========================================");

function terminateAll(exitCode = 0) {
  if (shuttingDown) {
    return;
  }
  shuttingDown = true;
  for (const child of children) {
    if (child.exitCode === null && child.signalCode === null) {
      try {
        child.kill("SIGTERM");
      } catch {
        // Ignore already exited child errors
      }
    }
  }
  setTimeout(() => process.exit(exitCode), 150);
}

function launchService(name, prefix, command, args) {
  const child = spawn(command, args, {
    cwd: repoRoot,
    env: process.env,
    stdio: ["ignore", "pipe", "pipe"],
  });

  attachPrefixedStream(child.stdout, prefix, process.stdout);
  attachPrefixedStream(child.stderr, prefix, process.stderr);

  child.on("error", (err) => {
    console.error(`${prefix} Failed to start ${name}: ${err.message}`);
    terminateAll(1);
  });

  child.on("exit", (code, signal) => {
    if (!shuttingDown) {
      const reason = signal ? `signal ${signal}` : `code ${code ?? 0}`;
      console.error(`${prefix} ${name} exited unexpectedly (${reason}). Stopping remaining services.`);
      terminateAll(code && code !== 0 ? code : 1);
    }
  });

  children.push(child);
  return child;
}

launchService("backend", "[backend]", pythonBin, [
  "-m",
  "uvicorn",
  "src.api:app",
  "--host",
  "127.0.0.1",
  "--port",
  "8000",
]);

if (!backendOnly) {
  launchService("frontend", "[frontend]", process.execPath, [
    path.join(repoRoot, "frontend", "dev-server.mjs"),
  ]);
}

process.on("SIGINT", () => terminateAll(0));
process.on("SIGTERM", () => terminateAll(0));
