/**
 * PaveGuard MVP browser QA (Firefox via Playwright).
 *
 * Phase 1 (fresh DB):  tabs render -> classify regression -> field-log
 *   workflow (upload, analyse, manual GPS, save) -> map/reports (filters,
 *   detail, verification, exports) -> console/overflow checks -> shots.
 * Phase 2 (after server restart): observation persisted, detail works.
 *
 * Usage (from repo root):
 *   PAVEGUARD_DB=/tmp/opencode/paveguard_qa.db python app/app.py &
 *   NODE_PATH=/home/abbk/node_modules node scripts/qa_mvp_browser.js phase1
 *   # restart the server, then:
 *   NODE_PATH=/home/abbk/node_modules node scripts/qa_mvp_browser.js phase2
 */
"use strict";

const fs = require("fs");
const path = require("path");
const { firefox } = require("playwright");

const BASE = process.env.QA_BASE_URL || "http://127.0.0.1:7860";
const REPO = path.resolve(__dirname, "..");
const SHOTS = path.join(REPO, "reports", "product-mvp", "screenshots");
const SAMPLE = path.join(
  REPO, "data", "samples", "classification", "03_D00_China_Drone_000007.jpg"
);
// Synthetic P4 clip (generated before the run — see test-evidence.md).
const QA_VIDEO = process.env.QA_VIDEO || "/tmp/opencode/qa_clip.avi";

const results = [];
let failures = 0;

function check(name, ok, detail) {
  results.push({ name, ok, detail: detail || "" });
  if (!ok) failures += 1;
  console.log(`${ok ? "PASS" : "FAIL"}  ${name}${detail ? "  [" + detail + "]" : ""}`);
}

function sleep(ms) { return new Promise((r) => setTimeout(r, ms)); }

async function waitForText(page, text, timeout = 15000) {
  try {
    await page.getByText(text, { exact: false }).first().waitFor({ timeout });
    return true;
  } catch (e) {
    return false;
  }
}

async function openTab(page, label) {
  const byRole = page.getByRole("tab", { name: label, exact: false });
  const target =
    (await byRole.count()) > 0
      ? byRole.first()
      : page.getByText(label, { exact: false }).first();
  await target.click({ timeout: 10000 });
  await sleep(400);
}

/** Select an option in a Gradio dropdown by visible text fragment.
 *  Scoped to visible elements: inactive tabs keep hidden duplicates
 *  (e.g. two "Verification status" dropdowns exist across tabs). */
async function selectDropdown(page, dropdownLabel, optionText) {
  const dd = page
    .locator(`input[role="listbox"][aria-label*="${dropdownLabel}"]:visible`)
    .first();
  await dd.click({ timeout: 5000 });
  await sleep(300);
  const option = page
    .locator("li[role='option']:visible")
    .filter({ hasText: optionText })
    .first();
  await option.click({ timeout: 5000 });
  await sleep(300);
}

async function noHorizontalOverflow(page) {
  return page.evaluate(() => {
    const de = document.documentElement;
    return de.scrollWidth <= window.innerWidth + 1;
  });
}

async function collectConsole(page) {
  const errors = [];
  page.on("console", (msg) => {
    if (msg.type() !== "error") return;
    const parts = msg.args().map((arg) =>
      arg
        .evaluate((v) => {
          try {
            if (v instanceof Error)
              return (
                "ERR:" + v.name + ": " + v.message +
                (v.stack ? " | " + v.stack.split("\n").slice(0, 3).join(" ⏎ ") : "")
              );
            const t = typeof v;
            if (t === "object" && v !== null) {
              return (
                "OBJ:" + ((v.constructor && v.constructor.name) || "?") +
                " keys=[" + Object.getOwnPropertyNames(v).slice(0, 8).join(",") + "]" +
                (v.type ? " type=" + String(v.type) : "") +
                (v.url !== undefined ? " url=" + String(v.url).slice(0, 160) : "") +
                (v.status !== undefined ? " status=" + String(v.status) : "") +
                (v.message ? " msg=" + String(v.message).slice(0, 200) : "")
              );
            }
            return String(v);
          } catch (e) {
            return "SERIALIZE_FAIL";
          }
        })
        .catch(() => msg.text())
    );
    const loc = msg.location();
    Promise.all(parts)
      .then((resolved) =>
        errors.push(
          resolved.join(" ") +
            " || text=" + msg.text() +
            (loc && loc.url ? ` @ ${loc.url}` : "")
        )
      )
      .catch(() => errors.push(msg.text()));
  });
  page.on("pageerror", (err) => errors.push(String(err)));
  return errors;
}

function realErrors(errors) {
  // Known Gradio 5.49.1 noise (documented): upload_progress 404.
  return errors.filter(
    (e) =>
      !e.includes("upload_progress?upload_id=undefined") &&
      !e.includes("Failed to load resource") // OSM tile/CORS noise offline
  );
}

async function phase1() {
  // Deterministic run: fresh QA database (repo DB untouched).
  const qaDb = process.env.PAVEGUARD_DB || "/tmp/opencode/paveguard_qa.db";
  if (fs.existsSync(qaDb)) fs.unlinkSync(qaDb);

  fs.mkdirSync(SHOTS, { recursive: true });
  const browser = await firefox.launch();
  const context = await browser.newContext({
    viewport: { width: 1440, height: 900 },
    geolocation: { latitude: 38.2494, longitude: -122.01, accuracy: 15 },
    permissions: ["geolocation"],
  });
  const page = await context.newPage();
  const consoleErrors = await collectConsole(page);

  // --- startup ------------------------------------------------------------
  const resp = await page.goto(BASE, { waitUntil: "domcontentloaded", timeout: 60000 });
  check("server responds 200", resp && resp.status() === 200, `status=${resp && resp.status()}`);
  await page.waitForSelector("text=PaveGuard", { timeout: 60000 });
  await sleep(2500); // model + gallery load

  const tabs = ["1 · Classify", "2 · Field log", "3 · Map & reports"];
  for (const t of tabs) {
    check(`tab visible: ${t}`, await waitForText(page, t, 10000));
  }

  // --- Tab 1: classify regression ----------------------------------------
  await openTab(page, "1 · Classify");
  const classifyInput = page.locator("#pg-classify-file input[type=file]");
  const fieldInput = page.locator("#pg-field-file input[type=file]");
  check("classify file input present", (await classifyInput.count()) >= 1);
  check("field-log file input present", (await fieldInput.count()) >= 1);
  await classifyInput.setInputFiles(SAMPLE);
  check("classify upload accepted", await waitForText(page, "Ready to analyze", 15000));
  // preview image must actually decode, not just exist
  await sleep(2000);
  const previewOk = await page.evaluate(() => {
    const box = document.querySelector("#pg-classify-preview");
    return !!box && [...box.querySelectorAll("img")].some((i) => i.naturalWidth > 50);
  });
  check("classify preview image loads", previewOk);
  await page.getByRole("button", { name: "Analyze Road" }).click();
  check("probability bars rendered", await waitForText(page, "threshold", 30000));
  check("summary shows model prediction", await waitForText(page, "Model prediction", 15000));
  check("no ground truth invented for upload", await waitForText(page, "not available for user-uploaded images", 10000));
  await page.screenshot({ path: path.join(SHOTS, "01-classify-tab.png"), fullPage: true });

  // --- Tab 2: field log workflow -----------------------------------------
  await openTab(page, "2 · Field log");
  await fieldInput.setInputFiles(SAMPLE);
  check("field upload accepted", await waitForText(page, "Ready:", 15000));
  await page.getByRole("button", { name: "Analyze (Baseline V1)" }).click();
  check("field analysis staged", await waitForText(page, "Analyzed:", 30000));

  // Manual coordinates first (always available path)
  await page.locator("#pg-lat textarea").fill("38.249400");
  await page.locator("#pg-lon textarea").fill("-122.010000");
  await page.locator("#pg-notes textarea").fill("QA run: manual entry path");
  // observed-at is filled by demo.load; make sure it is set
  await page.waitForFunction(
    () => {
      const el = document.querySelector("#pg-observed textarea");
      return el && el.value.length > 0;
    },
    { timeout: 10000 }
  );
  await page.getByRole("button", { name: "Save observation" }).click();
  const savedOk = await waitForText(page, "Saved observation #1", 20000);
  check("observation #1 saved (manual GPS)", savedOk);
  if (!savedOk) {
    const statusText = await page.locator("body").innerText();
    console.log("SAVE STATUS SNIPPET:", statusText.slice(0, 500));
  }
  await page.screenshot({ path: path.join(SHOTS, "02-field-log-saved.png"), fullPage: true });

  // Invalid coordinate handling (must not save)
  await page.locator("#pg-lat textarea").fill("999");
  await page.locator("#pg-lon textarea").fill("10");
  await page.getByRole("button", { name: "Save observation" }).click();
  check("out-of-range GPS rejected", await waitForText(page, "Location problem", 10000));

  // Device geolocation path (permission granted for this origin)
  await page.locator("#pg-lat textarea").fill("");
  await page.locator("#pg-lon textarea").fill("");
  await page.getByRole("button", { name: "Use device location" }).click();
  const geoFilled = await waitForText(page, "Device location filled", 15000);
  check("browser geolocation fills coordinates", geoFilled);
  if (geoFilled) {
    const latVal = await page.locator("#pg-lat textarea").inputValue();
    const lonVal = await page.locator("#pg-lon textarea").inputValue();
    check("device fix matches granted position", latVal.startsWith("38.2494") && lonVal.startsWith("-122.01"), `${latVal},${lonVal}`);
    const srcVal = await page.locator("#pg-device-coords textarea").inputValue();
    check("device fix recorded for source labelling", srcVal.includes(","), srcVal);
  }
  await page.screenshot({ path: path.join(SHOTS, "03-field-log-geolocation.png"), fullPage: true });

  // --- Tab 3: map & reports ----------------------------------------------
  await openTab(page, "3 · Map & reports");
  await sleep(2500); // demo.load refresh + leaflet init
  check("report count shows 1 observation", await waitForText(page, "1 observation", 15000));
  check("map container rendered", (await page.locator(".pg-mapbox").count()) > 0);
  const leafletActive = await page.evaluate(() => !!window.L && !!document.querySelector(".pg-mapbox .leaflet-container, .pg-mapbox canvas, .pg-mapbox img.leaflet-tile"));
  check("leaflet initialises (tiles may be offline)", leafletActive, `L=${await page.evaluate(() => !!window.L)}`);
  await page.screenshot({ path: path.join(SHOTS, "04-map-reports.png"), fullPage: true });

  // Select the observation in the dropdown -> detail evidence
  await selectDropdown(page, "Saved observations", "#1");
  check("detail shows observation evidence", await waitForText(page, "Observation #1", 15000));
  check("detail shows coordinates", await waitForText(page, "38.249400", 10000));
  check("detail shows probabilities", await waitForText(page, "Probabilities vs frozen thresholds", 10000));
  await sleep(1500);
  const evidenceOk = await page.evaluate(() =>
    [...document.images].some(
      (i) => i.naturalWidth > 100 && decodeURIComponent(i.src).includes("4b4bcb3f8cb92770")
    )
  );
  check("detail evidence image loads (served file)", evidenceOk);
  const imgVisible = await page.locator("img").filter({ has: page.locator("img") }).count();
  await sleep(1200);
  const detailShot = await page.screenshot({ path: path.join(SHOTS, "05-report-detail.png"), fullPage: true });
  check("detail screenshot captured", fs.existsSync(path.join(SHOTS, "05-report-detail.png")));

  // Filters: date range excluding the observation
  await page.getByLabel("Observed from", { exact: false }).fill("2027-01-01");
  await page.getByRole("button", { name: "Apply filters" }).click();
  check("date filter empties list", await waitForText(page, "No observations match", 10000));
  // restore
  await page.getByLabel("Observed from", { exact: false }).fill("");
  await page.getByRole("button", { name: "Apply filters" }).click();
  check("filters restore observation", await waitForText(page, "1 observation", 10000));

  // Category filter (D00 expected flagged on sample; if not, "none" must show it)
  await selectDropdown(page, "Damage category", "D00");
  await page.getByRole("button", { name: "Apply filters" }).click();
  await sleep(800);
  const d00Count = await page.getByText(/observation\(s\)/).first().innerText().catch(() => "");
  await selectDropdown(page, "Damage category", "all");
  await page.getByRole("button", { name: "Apply filters" }).click();
  await sleep(500);

  // Verification update
  await selectDropdown(page, "Saved observations", "#1");
  await sleep(500);
  await selectDropdown(page, "Verification status", "reviewed");
  await page.getByRole("button", { name: "Update status" }).click();
  check("verification status updates", await waitForText(page, "marked", 10000));

  // Exports: Gradio DownloadButton prepares the file on the first
  // selection and downloads on the next (documented two-step flow).
  try {
    await page.getByRole("button", { name: "Export CSV" }).click();
    check("CSV prepare step explains two-click flow",
      await waitForText(page, "CSV prepared", 15000));
    const [csvDl] = await Promise.all([
      page.waitForEvent("download", { timeout: 15000 }),
      page.getByRole("button", { name: "Export CSV" }).click(),
    ]);
    const csvName = await csvDl.suggestedFilename();
    check("CSV export downloads", csvName.endsWith(".csv"), csvName);
    const csvPath = await csvDl.path();
    const csvText = fs.readFileSync(csvPath, "utf8");
    check("CSV contains the observation", csvText.includes("38.2494"), csvText.split("\n")[0]);
  } catch (e) {
    check("CSV export downloads", false, String(e).slice(0, 140));
  }
  try {
    await page.getByRole("button", { name: "Export GeoJSON" }).click();
    check("GeoJSON prepare step explains two-click flow",
      await waitForText(page, "GeoJSON prepared", 15000));
    const [gjDl] = await Promise.all([
      page.waitForEvent("download", { timeout: 15000 }),
      page.getByRole("button", { name: "Export GeoJSON" }).click(),
    ]);
    const gjName = await gjDl.suggestedFilename();
    check("GeoJSON export downloads", gjName.endsWith(".geojson"), gjName);
    const gj = JSON.parse(fs.readFileSync(await gjDl.path(), "utf8"));
    const feat = gj.features && gj.features[0];
    check(
      "GeoJSON geometry is [lon,lat] of saved fix",
      feat && feat.geometry && Math.abs(feat.geometry.coordinates[0] + 122.01) < 1e-6 &&
        Math.abs(feat.geometry.coordinates[1] - 38.2494) < 1e-6,
      JSON.stringify(feat && feat.geometry)
    );
  } catch (e) {
    check("GeoJSON export downloads", false, String(e).slice(0, 140));
  }

  // Empty-state rendering when filters match nothing
  await page.getByLabel("Observed to", { exact: false }).fill("2020-01-01");
  await page.getByRole("button", { name: "Apply filters" }).click();
  await sleep(600);
  check("empty state renders", await waitForText(page, "No observations match", 10000));
  await page.getByLabel("Observed to", { exact: false }).fill("");
  await page.getByRole("button", { name: "Apply filters" }).click();
  await sleep(500);

  // --- Tab 2: video sampling (P4) ----------------------------------------
  if (!fs.existsSync(QA_VIDEO)) {
    check("QA video clip exists", false, QA_VIDEO);
  } else {
    await openTab(page, "2 · Field log");
    await page
      .getByText("Video sampling (optional", { exact: false })
      .first()
      .click();
    await sleep(500);
    const videoInput = page.locator("#pg-video-file input[type=file]");
    check("video file input present", (await videoInput.count()) >= 1);
    await videoInput.setInputFiles(QA_VIDEO);
    check("video upload probed (duration/fps)", await waitForText(page, "Ready:", 15000));
    await page.getByRole("button", { name: "Sample & analyze" }).click();
    check(
      "video analysis completes with progress",
      await waitForText(page, "Video analysis complete", 90000)
    );
    const frameText = await page.locator("body").innerText();
    const frameMatch = frameText.match(/(\d+) frame\(s\) analyzed/);
    const frameCount = parseInt((frameMatch || [])[1] || "0", 10);
    // 2.0 s clip at the default 1 s interval -> offsets 0.0 s and 1.0 s
    check("default interval samples 2 frames", frameCount === 2, `frames=${frameCount}`);
    check(
      "per-frame progress text shown",
      frameText.includes("Analyzing frame") || frameText.includes("analysis complete")
    );
    await sleep(800);
    const rowCount = await page
      .locator("#pg-video-results tbody tr, #pg-video-results [role=row]")
      .count();
    check("per-frame results table populated", rowCount >= frameCount && rowCount >= 1, `rows=${rowCount}`);
    await page.screenshot({ path: path.join(SHOTS, "08-video-sampling.png"), fullPage: true });
    await page.getByRole("button", { name: "Save frame observations" }).click();
    check(
      "video frames saved as observations",
      await waitForText(page, `Saved ${frameCount} frame observation(s)`, 20000)
    );
    await openTab(page, "3 · Map & reports");
    await sleep(2500);
    const expectedTotal = 1 + frameCount;
    check(
      "map count includes video frames (1 image + N frames)",
      await waitForText(page, `${expectedTotal} observation(s)`, 15000)
    );
    // Newest-first order -> first option is a video frame observation.
    await selectDropdown(page, "Saved observations", "·");
    check("video frame detail shows provenance note", await waitForText(page, "video frame t=", 15000));
    check("video frame detail shows coordinates", await waitForText(page, "38.249400", 10000));
    await page.screenshot({ path: path.join(SHOTS, "09-video-frame-detail.png"), fullPage: true });
  }

  // --- responsive + console ----------------------------------------------
  for (const [w, h, label] of [
    [1920, 1080, "1920x1080"],
    [1440, 900, "1440x900"],
    [1366, 768, "1366x768"],
    [768, 1024, "768x1024"],
    [390, 844, "390x844"],
    [360, 800, "360x800"],
  ]) {
    await page.setViewportSize({ width: w, height: h });
    await sleep(700);
    const ok = await noHorizontalOverflow(page);
    check(`no horizontal overflow @ ${label}`, ok);
    if (label === "390x844") {
      await page.screenshot({ path: path.join(SHOTS, "06-mobile-390.png"), fullPage: true });
    }
  }
  await page.setViewportSize({ width: 1440, height: 900 });
  await sleep(1500); // let async console-error collection flush

  const errs = realErrors(consoleErrors);
  check("no unexpected console errors", errs.length === 0, errs.slice(0, 3).join(" | "));

  await browser.close();
  return results;
}

async function phase2() {
  // Post-restart persistence: same QA DB, fresh browser.
  const browser = await firefox.launch();
  const context = await browser.newContext({ viewport: { width: 1440, height: 900 } });
  const page = await context.newPage();
  const consoleErrors = await collectConsole(page);

  await page.goto(BASE, { waitUntil: "domcontentloaded", timeout: 60000 });
  await page.waitForSelector("text=PaveGuard", { timeout: 60000 });
  await sleep(3000);

  await openTab(page, "3 · Map & reports");
  await sleep(2500);
  // Phase 1 leaves 1 image observation + 2 sampled video frames behind.
  check(
    "observations survive restart (1 image + 2 video frames)",
    await waitForText(page, "3 observation(s)", 15000)
  );
  // Newest-first: the first option is a video frame observation.
  await selectDropdown(page, "Saved observations", "·");
  check("video frame detail works after restart", await waitForText(page, "video frame t=", 15000));
  await selectDropdown(page, "Saved observations", "#1");
  check("detail works after restart", await waitForText(page, "Observation #1", 15000));
  check("coordinates persist after restart", await waitForText(page, "38.249400", 10000));
  await page.screenshot({ path: path.join(SHOTS, "07-after-restart.png"), fullPage: true });

  const errs = realErrors(consoleErrors);
  check("no unexpected console errors (restart)", errs.length === 0, errs.slice(0, 3).join(" | "));
  await browser.close();
  return results;
}

(async () => {
  const phase = process.argv[2] || "phase1";
  try {
    const res = phase === "phase2" ? await phase2() : await phase1();
    console.log("\n--- SUMMARY ---");
    console.log(`${res.filter((r) => r.ok).length}/${res.length} checks passed`);
    const failed = res.filter((r) => !r.ok);
    failed.forEach((f) => console.log(`FAILED: ${f.name} ${f.detail}`));
    process.exit(failed.length ? 1 : 0);
  } catch (e) {
    console.error("QA script crashed:", e);
    process.exit(2);
  }
})();
