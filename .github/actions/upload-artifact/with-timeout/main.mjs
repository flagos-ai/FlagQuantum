import { spawn, spawnSync } from "node:child_process";
import { existsSync, truncateSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const DEFAULT_TIMEOUT_MS = 100_000;
const KILL_GRACE_MS = 5_000;
const DEFAULT_RETRY_DELAY_MS = 0;

function integerEnvironment(name, fallback) {
  const raw = process.env[name];
  if (raw === undefined || raw === "") {
    return fallback;
  }
  const value = Number(raw);
  if (!Number.isSafeInteger(value) || value <= 0) {
    throw new Error(`${name} must be a positive integer; received ${raw}`);
  }
  return value;
}

function signalProcessTree(child, signal) {
  if (child.pid === undefined) {
    return;
  }
  if (process.platform === "win32") {
    const result = spawnSync(
      "taskkill",
      ["/pid", String(child.pid), "/T", "/F"],
      { stdio: "ignore", windowsHide: true },
    );
    if (result.error) {
      child.kill("SIGKILL");
    }
    return;
  }
  try {
    process.kill(-child.pid, signal);
  } catch (error) {
    if (error?.code !== "ESRCH") {
      child.kill(signal);
    }
  }
}

function delay(milliseconds) {
  return new Promise((resolveDelay) => setTimeout(resolveDelay, milliseconds));
}

function runUploader(entrypoint, timeoutMs) {
  return new Promise((resolveResult) => {
    const child = spawn(process.execPath, [entrypoint], {
      cwd: process.cwd(),
      detached: process.platform !== "win32",
      env: process.env,
      stdio: "inherit",
    });
    let settled = false;
    let timedOut = false;
    let killTimer;
    const finish = (result) => {
      if (settled) {
        return;
      }
      settled = true;
      clearTimeout(deadline);
      clearTimeout(killTimer);
      resolveResult(result);
    };
    const deadline = setTimeout(() => {
      timedOut = true;
      console.error(
        `::error title=Artifact upload timed out::Upload attempt exceeded ${timeoutMs} ms; terminating the uploader process tree.`,
      );
      signalProcessTree(child, "SIGTERM");
      killTimer = setTimeout(() => {
        signalProcessTree(child, "SIGKILL");
      }, KILL_GRACE_MS);
    }, timeoutMs);

    child.once("error", (error) => {
      finish({ error });
    });
    child.once("exit", (code, signal) => {
      finish({ code, signal, timedOut });
    });
  });
}

async function main() {
  const actionDirectory = dirname(fileURLToPath(import.meta.url));
  const entrypoint = resolve(
    process.env.FQ_ARTIFACT_UPLOAD_ENTRYPOINT ??
      resolve(actionDirectory, "../vendor/dist/upload/index.js"),
  );
  const timeoutMs = integerEnvironment(
    "FQ_ARTIFACT_ATTEMPT_TIMEOUT_MS",
    DEFAULT_TIMEOUT_MS,
  );
  const retryDelayMs = integerEnvironment(
    "FQ_ARTIFACT_RETRY_DELAY_MS",
    DEFAULT_RETRY_DELAY_MS,
  );

  if (!existsSync(entrypoint)) {
    console.error(`::error::Artifact uploader entrypoint is missing: ${entrypoint}`);
    process.exitCode = 1;
    return;
  }
  if (process.env.GITHUB_OUTPUT) {
    truncateSync(process.env.GITHUB_OUTPUT, 0);
  }

  if (retryDelayMs > 0) {
    console.log(
      `Waiting ${retryDelayMs} ms before retrying artifact finalization.`,
    );
    await delay(retryDelayMs);
  }

  const result = await runUploader(entrypoint, timeoutMs);
  if (result.error) {
    console.error(`::error::Unable to start the artifact uploader: ${result.error}`);
    process.exitCode = 1;
  } else if (result.timedOut) {
    process.exitCode = 124;
  } else if (result.code !== 0) {
    console.error(
      `::error title=Artifact upload failed::Uploader exited with code ${result.code}${result.signal ? ` after signal ${result.signal}` : ""}.`,
    );
    process.exitCode = result.code ?? 1;
  }
}

await main();
