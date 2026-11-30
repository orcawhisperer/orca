import test from "node:test";
import assert from "node:assert/strict";
import { existsSync, readFileSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";

import { EXPECTED_EXTENSION_ID } from "../protocol.js";
import { deriveExtensionIdFromManifest } from "../scripts/derive-extension-id.mjs";

const __dirname = dirname(fileURLToPath(import.meta.url));
const extRoot = resolve(__dirname, "..");
const manifestPath = resolve(extRoot, "manifest.json");

const PNG_MAGIC = Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]);
const EXPECTED_ICON_SIZES = ["16", "32", "48", "128"];
const EXPECTED_PUBLIC_KEY =
  "MIIBIjANBgkqhkiG9w0BAQEFAAOCAQ8AMIIBCgKCAQEA2sqkBZ9qLhsNpvr8kwkmFpSXsIGwyNvmGPcsL8ix5doPNmsuIm1vqX7+zffTpQVsSAvlysEXsTF7dlbbEDG5kpdqGXjc3bB4YJBXTuddZePZDssGjnN7Y/f5SqJmeVNngo+lnlyuKubDyLkbSUnEq6aNPsVETevN1qPc90KHFbaJLTbib0+EXK7VkCjci2P84CmRRZI97kttFosydsZhfVJIDEvrFIFadSj0q3wvOsm/sbGMzhvieN+f/cELVhG6yNjz7t3eQo3MqXSapWh0l8rji2ohxBRR0xAZOo0xTsq0/cXLk3wa9JdeH4ThK+7el378b+vBTA8jSTuuotWXIQIDAQAB";

function readPngDimensions(buf) {
  assert.ok(buf.length >= 24, "PNG buffer must be at least 24 bytes");
  assert.deepEqual(
    buf.subarray(0, 8),
    PNG_MAGIC,
    "Icon file must begin with valid PNG magic bytes",
  );
  assert.equal(buf.subarray(12, 16).toString("ascii"), "IHDR");
  return {
    width: buf.readUInt32BE(16),
    height: buf.readUInt32BE(20),
  };
}

test("manifest.json preserves deterministic key, icons, and toolbar action icons", () => {
  const manifest = JSON.parse(readFileSync(manifestPath, "utf8"));

  // Preserve the exact public key so the deterministic Chromium/Brave extension ID never changes.
  assert.equal(manifest.key, EXPECTED_PUBLIC_KEY);
  assert.equal(deriveExtensionIdFromManifest(manifestPath), EXPECTED_EXTENSION_ID);
  assert.equal(EXPECTED_EXTENSION_ID, "impkpchfibifmcehmadlbcgchiaccean");

  assert.ok(manifest.icons && typeof manifest.icons === "object", "manifest.icons must be defined");
  assert.ok(
    manifest.action && typeof manifest.action === "object",
    "manifest.action must be defined",
  );
  assert.equal(manifest.action.default_title, "Orca Browser Bridge");
  assert.ok(
    manifest.action.default_icon && typeof manifest.action.default_icon === "object",
    "manifest.action.default_icon must be defined",
  );

  for (const size of EXPECTED_ICON_SIZES) {
    const expectedRelPath = `icons/icon${size}.png`;
    assert.equal(manifest.icons[size], expectedRelPath);
    assert.equal(manifest.action.default_icon[size], expectedRelPath);

    const absPath = resolve(extRoot, expectedRelPath);
    assert.ok(existsSync(absPath), `Referenced icon must exist: ${expectedRelPath}`);

    const bytes = readFileSync(absPath);
    const { width, height } = readPngDimensions(bytes);
    const dim = Number(size);
    assert.equal(width, dim, `${expectedRelPath} width must be ${dim}px`);
    assert.equal(height, dim, `${expectedRelPath} height must be ${dim}px`);
  }
});
