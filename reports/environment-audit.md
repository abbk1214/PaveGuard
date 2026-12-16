# PaveGuard — Week 1 Environment Audit

**Date:** 2026-12-08
**Auditor:** Abbas (registration ID **F2024AI046**), research lead
**Scope:** Phase 0 environment inspection for the AI335L / CS455L semester project.

All statements below were produced by running the listed command in this
environment. Nothing is assumed: where a tool was not observed working, it is
listed as a blocker. The commands were executed with AI coding assistance;
every figure quoted here is a direct observation of this machine, not an
estimate.

---

## 1. Working directory and Git state

| Item | Finding |
| --- | --- |
| Project directory | `/home/abbk/Projects/DLLPRO` (empty at start of the session) |
| Pre-existing content | **None.** The directory contained no files, so no unrelated project was overwritten and no user work was touched. |
| Parent Git repo | `/home/abbk` was a Git repository with unrelated modified/untracked files (a separate legal-website project). It was **not** modified. |
| Git repo for PaveGuard | A **new** repository was initialised inside `/home/abbk/Projects/DLLPRO` (`git init`), so PaveGuard history is completely separate from the parent repo. |
| Branch | `main` |
| Commits at audit time | 0 (scaffold created during this session) |
| Remotes | none yet — see §6 |
| Git identity | `Abbas <abbaschill234@gmail.com>` (from global Git config) |

Evidence:

```
$ git rev-parse --show-toplevel      # before init
/home/abbk                            # parent repo — unrelated work present
$ git init && git rev-parse --show-toplevel
/home/abbk/Projects/DLLPRO            # PaveGuard repo, isolated
```

**Isolation decision.** The parent repository `/home/abbk` holds unrelated
client projects (legal/insurance websites) with uncommitted changes. All
PaveGuard work is confined to `/home/abbk/Projects/DLLPRO`, which is now its
own repository. The parent repo was neither committed to nor modified.

## 2. Python and ML toolchain

| Component | Version / status | Evidence |
| --- | --- | --- |
| Python (system) | 3.12.3 | `python3 --version` |
| `pip` | 24.0 (system, PEP 668 externally-managed) | `pip3 --version` |
| `uv` | 0.11.26 | `uv --version` |
| Virtual environment | Created at `.venv/` (git-ignored) | `python3 -m venv .venv` |
| PyTorch | **2.15.0+cpu installed and verified** | `.venv/bin/python -c "import torch"` |
| torchvision | **0.29.2+cpu installed and verified** | same |
| Ultralytics | **8.4.230 installed and verified** | `import ultralytics` |
| Albumentations | **2.0.8 installed and verified** | `import albumentations` |
| OpenCV (headless) | **5.1.0 installed and verified** | `import cv2` |
| pandas / NumPy / scikit-learn / matplotlib / Pillow / PyYAML / tqdm | 2.3.3 / 2.3.5 / 1.7.2 / 3.10.8 / 12.1.0 / 6.0.3 / 4.68.0 — installed and import-verified | `.venv/bin/python` import test |
| Gradio | **Not installed in Week 1.** Deployment is a Week 4 activity and is explicitly out of scope for this week; the version is pinned in `requirements.txt` only. | — |

PyTorch was installed from the CPU wheel index
(`--extra-index-url https://download.pytorch.org/whl/cpu`). A GPU was **not**
verified as present; Week 2/3 training should be run on Colab or a GPU host
and the choice recorded in the experiment log.

### Version verification method
Every pinned version in `requirements.txt` was checked against the live PyPI
JSON API (`https://pypi.org/pypi/<pkg>/<version>/json`) for existence and
Python 3.12 wheel availability, and the whole set was then installed into
`.venv` and imported. `torch==2.15.0` and `torchvision==0.29.2` are a
compatible pair (torchvision 0.29.2 declares `torch>=2.14.0`).

## 3. Documentation tooling

| Tool | Status | Consequence |
| --- | --- | --- |
| `pdflatex` / `xelatex` | **Not installed** | Proposal PDF is produced with ReportLab, not LaTeX. |
| `pandoc` | **Not installed** | Same. |
| `wkhtmltopdf` / `weasyprint` | **Not installed** | Same. |
| `reportlab` + `pypdf` | Installed in `.venv` (ReportLab 5.1.3, pypdf 7.3.1) | `scripts/build_proposal_pdf.py` renders and then **verifies the page count is ≤ 2**. |

## 4. Browser / QA tooling

| Tool | Status |
| --- | --- |
| Playwright CLI | 1.64.1 present (`npx playwright --version`) |
| Playwright browsers | Installed under `~/.cache/ms-playwright`: chromium 1234/1248/1254/1255, headless-shell 1248/1254/1255, firefox 1555/1572, webkit 2370/2380, ffmpeg 1011/1013 |
| Playwright MCP | Registered in the tool catalog (`browser_navigate`, `browser_snapshot`, `browser_take_screenshot`, `browser_resize`, `browser_run_code_unsafe`, …) |
| Chrome DevTools MCP | Registered in the catalog, but **no Google Chrome binary is installed** on this host (`chromium`, `chromium-browser`, `google-chrome`, `firefox` all absent from `PATH`). Chromium binaries exist only inside the Playwright cache. |

**Consequence.** Visual/browser QA for Week 1 will use the Playwright MCP
against the Playwright-managed Chromium. Chrome DevTools MCP is treated as
**unavailable** and is not claimed as evidence anywhere in the reports.

## 5. GitHub CLI

| Item | Finding |
| --- | --- |
| `gh` version | 2.45.0 (2025-07-18) |
| Authentication | **Logged in** as `abbk1214` (token scopes: `gist`, `read:org`, `repo`, `workflow`); git protocol `https` |
| Existing repositories | `owen-sons-truck`, `kaizen-os`, `daily-deen` — all unrelated to PaveGuard |
| `abbk1214/paveguard-road-damage-detection` | **Does not exist** (`gh repo view` → "Could not resolve to a Repository") |

The target remote therefore does not yet exist and must be **created**, not
overwritten. Creating it is left to the team leader's instruction step below;
nothing is pushed automatically from this session.

## 6. Agent, skill and MCP inventory (observed)

**Specialist agents available:** `code-reviewer`, `creative-director`,
`delivery-orchestrator`, `explore`, `frontend-architect`, `general`,
`motion-specialist`, `research-analyst`, `security-reviewer`, `technical-qa`,
`ui-ux-architect`, `visual-qa`.

**Skills installed** (`~/.config/opencode/skills`): accessibility-performance,
cinematic-motion-engineering, client-business-research, creative-art-direction,
full-stack-integration-engineering, impeccable, motion,
premium-frontend-engineering, premium-ux-conversion, production-readiness,
shadcn, visual-browser-qa, visual-reference-reconstruction.
(`~/.agents/skills`: anysite-lead-generation, design-taste-frontend,
find-skills, frontend-design, github-actions-templates,
google-styleguides-skills, grill-me, improve-codebase-architecture,
landing-page-design, modern-python, tui-design, vercel-*,
web-design-guidelines.)

**MCP servers actually reachable in this session:** `context7` (live — used
for Ultralytics and Albumentations API confirmation), `playwright` (live),
`shadcn` (registered; not needed for this project), `chrome-devtools`
(registered but unusable — no Chrome binary), `open-design` (registered but
not required for a research project).

**Research tools:** `websearch` (live but returned no results for the
dataset queries attempted — see risks), `webfetch`, direct `curl` against
the **Crossref REST API**, the **OpenAlex API**, the **PyPI JSON API** and
publisher landing pages. Crossref/OpenAlex were the workhorses for
bibliographic verification because they return structured, citable metadata.

## 7. Course brief

`dll pr.pdf` was located at `/mnt/c/Users/office/Downloads/dll pr.pdf` and read
with `pypdf` (5 pages). It confirms the Week 1 deliverables used here:
research problem + literature table (8+ papers from 2024–2026, with a
limitations column) + dataset selection with sample inspection + GitHub
repository with a commit from every member + a proposal of **maximum 2 pages**
with at least 8 IEEE references. It also confirms the four-week schedule
(Week 1 proposal → Week 2 baseline → Week 3 improved model → Week 4
deployment), and that Week 2 is when the baseline model is built — so no
training is performed in this session.

## 8. Risks and blockers

| # | Risk / blocker | Impact | Mitigation adopted |
| --- | --- | --- | --- |
| R1 | `websearch` returned **no results** for RDD2022 / road-damage queries during this session. | Literature discovery cannot rely on the generic web-search integration. | Verification was performed directly against **Crossref**, **OpenAlex** and **publisher pages** via `curl`/`webfetch`, which is stronger evidence anyway. |
| R2 | Chrome DevTools MCP has no Chrome binary on this host. | No DevTools-based console/CSS inspection. | Use Playwright MCP (Chromium) instead; do not claim DevTools evidence. |
| R3 | RDD2022 access conditions. *(Resolved during the Week 1 dataset audit — this risk no longer applies.)* | — | **Resolved.** The dataset is **free and ungated** via Figshare (CC BY-SA 4.0), and the official **test annotations are definitively absent** (all 9,035 test folders contain images only). The study is therefore defined on a **leakage-aware re-split of the released train data** with a country hold-out. See `dataset-assessment.md` §1. |
| R4 | The full RDD2022 release is tens of GB and cannot be committed to Git. | Repository size. | `data/` holds a **download script and instructions only**; `.gitignore` excludes `data/raw`, `data/processed` and all weight files. |
| R5 | Teammate names, roll numbers and GitHub usernames are unknown. | Course brief requires a team table and one commit per member. | Placeholders are used, and the README states that each member must add their own row and make their own commit. **No fabricated contributions.** |
| R6 | No GPU verified on this host. | Week 2/3 training time. | Documented above; recommend Colab/GPU host for training, CPU-only for the audit utilities. |
| R7 | `pip` on the system Python is PEP 668 externally managed. | `pip install` fails system-wide. | All project installs go into `.venv/` (git-ignored). |
| R8 | Several candidate paper titles supplied in the brief could not be confirmed by any authoritative index. | Risk of citing non-existent work. | Every paper in the literature table carries a DOI or authoritative URL that was fetched and checked; unverifiable leads are listed as **rejected**, not silently dropped. |

## 9. Phase 0 conclusion

The environment is **adequate for Week 1**: the Python/ML stack is installed
and import-verified, bibliographic APIs are reachable, a PDF toolchain exists
and can enforce the 2-page cap, Git/GitHub tooling works, and Playwright is
available for visual verification of the rendered proposal.

Two items were listed as blockers at Phase 0 and were **resolved during the
Week 1 dataset audit**:

* **R3 (dataset access)** — RDD2022 is free and ungated via Figshare; the
  IEEE DataPort premise in the course brief is false. The genuine limitation
  is the permanent absence of the official test annotations, which is now
  handled by a documented leakage-aware re-split rather than left as an open
  risk.
* **R5 (team details)** — still open, and it still blocks the
  per-member-commit requirement. Placeholders are used and no contribution is
  fabricated on anyone's behalf.

Everything else in this table remains accurate.
