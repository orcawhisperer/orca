#!/usr/bin/env node
import { createHash } from "node:crypto";
import { readFileSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";

import {
  EXPECTED_EXTENSION_ID,
  chromeExtensionIdFromSha256Bytes,
} from "../protocol.js";

const __dirname = dirname(fileURLToPath(import.meta.url));
const manifestPath = resolve(__dirname, "..", "manifest.json");

export function deriveExtensionIdFromManifest(path = manifestPath) {
  const manifest = JSON.parse(readFileSync(path, "utf8"));
  if (typeof manifest.key !== "string" || manifest.key.trim().length === 0) {
    throw new Error(`manifest.json at ${path} is missing a valid "key" field`);
  }
  const der = Buffer.from(manifest.key, "base64");
  const digest = createHash("sha256").update(der).digest();
  return chromeExtensionIdFromSha256Bytes(digest);
}

const isDirectRun =
  process.argv[1] &&
  resolve(process.argv[1]) === fileURLToPath(import.meta.url);

if (isDirectRun) {
  const derived = deriveExtensionIdFromManifest(manifestPath);
  console.log(derived);
  if (derived !== EXPECTED_EXTENSION_ID) {
    console.error(
      `Extension ID mismatch: derived ${derived}, expected ${EXPECTED_EXTENSION_ID}`,
    );
    process.exit(1);
  }
}
