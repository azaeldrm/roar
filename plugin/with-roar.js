/**
 * Expo Config Plugin for Roar (`roar`):
 *
 * Configures consuming Android apps automatically during `expo prebuild`:
 * - `expo.useLegacyPackaging=true` — keeps native `.so` libraries compressed in the APK.
 * - `android.minSdkVersion` >= 31 — required for `Build.SOC_MODEL` / `Build.SOC_MANUFACTURER` and NIO atomic moves.
 * - `reactNativeArchitectures` — defaults to `arm64-v8a,x86_64` (unless `preserveArchitectures: true` or custom
 *   `architectures` is supplied).
 * - `roarArmArch` — deprecated/optional legacy override (accepted and forwarded as-is for compatibility; cleared when
 *   omitted). The pure-Rust single-library build (`libroar.so`) does not use `ggml` or `transcribe.cpp`.
 * - `roarHexagon` — Hexagon NPU backend is enabled by default on `arm64-v8a` (`libroar.so` +
 *   `assets/dsp/libroar_dsp_skel_v{73,75,79}.so`); pass `{ hexagon: false }` to set `roarHexagon=false` (omits
 *   `assets/dsp/` in prebuilt mode, or builds CPU+GPU only without the LLVM Hexagon toolchain in source mode; cleared
 *   otherwise).
 * - Host-app Gradle properties such as `roarPrebuiltDir` and `roarBuildFromSource` are left untouched by this plugin.
 *
 * Usage in `app.json`:
 *   "plugins": ["roar"]
 *   or: "plugins": [["roar", { "hexagon": false, "architectures": ["arm64-v8a"] }]]
 */

const MIN_SDK = 31;
const SUPPORTED_ARCHS = ["arm64-v8a", "x86_64"];

function loadConfigPlugins(config) {
  const paths = [];
  const projectRoot =
    config && config._internal && typeof config._internal.projectRoot === "string"
      ? config._internal.projectRoot.trim()
      : "";
  if (projectRoot) paths.push(projectRoot);
  const cwd = process.cwd();
  if (cwd && !paths.includes(cwd)) paths.push(cwd);
  if (!paths.includes(__dirname)) paths.push(__dirname);

  let lastErr;
  for (const spec of ["expo/config-plugins", "@expo/config-plugins"]) {
    let resolved;
    try {
      resolved = require.resolve(spec, { paths });
    } catch (err) {
      lastErr = err;
      continue;
    }
    return require(resolved);
  }
  throw lastErr;
}

function validateArchitectures(architectures) {
  if (architectures === undefined) return [...SUPPORTED_ARCHS];
  if (!Array.isArray(architectures) || architectures.length === 0) {
    throw new Error(`roar plugin: architectures must be a non-empty array of supported ABIs (${SUPPORTED_ARCHS.join(", ")})`);
  }
  const invalid = architectures.filter((a) => !SUPPORTED_ARCHS.includes(a));
  if (invalid.length > 0) {
    throw new Error(`roar plugin: unsupported Android architectures: ${invalid.join(", ")} (supported: ${SUPPORTED_ARCHS.join(", ")})`);
  }
  return [...new Set(architectures)];
}

function validateHexagon(raw) {
  if (raw === undefined || raw === null) return true;
  if (typeof raw !== "boolean") {
    throw new Error(`roar plugin: hexagon must be a boolean (got ${typeof raw})`);
  }
  return raw;
}

function normalizeOptions(options) {
  const opts = options && typeof options === "object" ? options : {};
  const armArch = opts.armArch !== undefined && opts.armArch !== null ? String(opts.armArch).trim() || null : null;
  const preserveArchitectures = Boolean(opts.preserveArchitectures);
  const architectures = preserveArchitectures ? null : validateArchitectures(opts.architectures);
  const hexagon = validateHexagon(opts.hexagon);
  return { armArch, preserveArchitectures, architectures, hexagon };
}

function removeGradleProp(properties, key) {
  return properties.filter((p) => !(p.type === "property" && p.key === key));
}

function setGradleProp(properties, key, value) {
  const filtered = removeGradleProp(properties, key);
  filtered.push({ type: "property", key, value: String(value) });
  return filtered;
}

function applyGradleProperties(properties, options = {}) {
  const norm = normalizeOptions(options);
  let out = [...properties];

  // Keep native .so libraries compressed in the APK.
  out = setGradleProp(out, "expo.useLegacyPackaging", "true");

  // Raise android.minSdkVersion to at least 31 while preserving any higher value set by the host app.
  const currentMin = Number(out.find((p) => p.type === "property" && p.key === "android.minSdkVersion")?.value ?? 0);
  if (!Number.isFinite(currentMin) || currentMin < MIN_SDK) {
    out = setGradleProp(out, "android.minSdkVersion", String(MIN_SDK));
  }

  if (!norm.preserveArchitectures && norm.architectures) {
    out = setGradleProp(out, "reactNativeArchitectures", norm.architectures.join(","));
  }

  out = norm.armArch ? setGradleProp(out, "roarArmArch", norm.armArch) : removeGradleProp(out, "roarArmArch");
  out = norm.hexagon === false ? setGradleProp(out, "roarHexagon", "false") : removeGradleProp(out, "roarHexagon");

  return out;
}

function withRoar(config, options = {}) {
  const { withGradleProperties } = loadConfigPlugins(config);
  // Validate early during config evaluation.
  const norm = normalizeOptions(options);
  return withGradleProperties(config, (cfg) => {
    cfg.modResults = applyGradleProperties(cfg.modResults, norm);
    return cfg;
  });
}

module.exports = withRoar;
module.exports.applyGradleProperties = applyGradleProperties;
module.exports.loadConfigPlugins = loadConfigPlugins;
module.exports.normalizeOptions = normalizeOptions;
module.exports.validateArchitectures = validateArchitectures;
module.exports.validateHexagon = validateHexagon;
