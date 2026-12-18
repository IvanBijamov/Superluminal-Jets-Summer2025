# AGENTS.md

Guide for coding agents in this repository. It is a physics research codebase (Ivan Bijamov with Prof. Michael Seifert). Read the whole file before you touch code. The rules come first and the project reference follows.

## Hard rules

- **NEVER** stage or commit `CHANGELOG_aniso_bugfixes_2026-03-07.md`. It is deliberately untracked.
- **NEVER** delete the `pytensor.config.cxx = "/usr/bin/clang++"` lines. Prof. Seifert needs them. Comment them out if you must.
- **NEVER** change the model or the physics without Ivan's sign-off (see "Physics preservation").
- Don't start a full MCMC run unless asked. Use smoke settings (see "Testing").
- Don't push unless asked. Ivan usually pushes.
- Never overwrite an existing `results/` folder.

## Scope and decisions

1. **Stay within the directive.** Do what was asked and nothing more. Don't refactor, rename, reformat, bump dependencies or "clean up" as a side effect. Keep small fixes small.
2. **Surface alternatives, don't act on them.** If you find a better approach, a bug or an inconsistency outside the task, report it as an option: what it is, why it matters, what it would change. Then carry on with the task.
3. **Ask before you:**
   - change the model (priors, likelihood, `wc` expression, parameterization, `δ`, bounds, start points)
   - change sampler settings that affect results (draws, tune, target_accept, chains, init)
   - change data cleaning or filtering (NaN masking, outlier strip, dec filter)
   - upgrade PyMC, PyTensor, ArviZ, pandas or numpy
   - delete or move data files, results or archived scripts
   - commit or push
4. **Decisions that change what a result means are Ivan's.** Present the measurements and the options. Don't act.

### Physics preservation

Label every model or inference change as one of these:
- **physics-neutral:** an exact symmetry or reparameterization, a post-hoc relabeling, or a pure refactor.
- **physics-altering:** new or changed priors, constraints, likelihood tweaks or data cuts.

Back a neutrality claim with a numerical check, such as matching log-density and gradients at fixed parameter points. Informative priors, hemisphere restrictions and other ad-hoc constraints used as sampler fixes are rejected by default.

## Code rules

### Keep it dead simple
- The code is the method. Write it as plainly as possible: no frameworks, registries, selector layers or clever structure.
- One plain script per model or task, with its settings as plain constants at the top. To change a setting, change the constant. Don't fork the script into near-copies.
- No defensive guards, attribute checks or refusals against misuse. A failure that only happens when someone misuses a flag is not a bug.
- Fix real bugs and wrong text. Propose removing things (unused arguments, dead branches, unused defaults) as readily as adding them.
- Reuse an existing function rather than copying it, unless the scripts are meant to stand alone.
- Prefer a plain choice with a one-sentence, citable reason over an engineered fix that is hard to justify later. When you propose a fix, also give the simplest alternative. If that is enough, pick it.
- Don't add terms or machinery to chase residuals the data can't explain. Report them as a limitation.

### Comments and docstrings
- Sparse: about one comment line per ten lines of code.
- Each comment is one short sentence on one line, saying what or why. No narrative.
- Comment a constant inline with its units and source, e.g. `ROI_RMAX = 3.0  # Radius of the region of interest, arcsec`.
- Point to the script that holds the evidence instead of explaining it, e.g. `# ... (testing_script_archive/window_check.py)`.
- Every script's docstring says what it does, why, and how to run it. It states what is done, not the evidence, test results or history.
- Docstrings are numpy-style, because the local docs render them.
- No literal paths. Take them from one paths module (none exists yet, see "Known inconsistencies").

### Scripts that make outputs
- A figure script draws the figure and prints the numbers it shows. Nothing else.
- No notes, flags or caption text inside plots. That goes in the written caption.
- Known-case tests, sensitivity sweeps and diagnostics live in `testing_script_archive/`, not in the production scripts.

### Style
- Match the existing style: numpy docstrings, `# ---- Section ----` banners, Black-ish formatting (`black` is a dependency).
- Don't run a formatter over whole files.

## Environment

- Python 3.13 (`.python-version`), managed with **uv** (`uv.lock`), venv in `.venv/`.
- Pinned and installed: **PyMC 5.23.0, PyTensor 2.31.7, ArviZ 0.21.0**. Don't relax pins or upgrade packages as a fix.
- Run everything through `uv run`. The modules import each other by bare name, so run from inside `scripts/` or put `scripts/` on the path:
  ```bash
  uv run python scripts/PyMC_Pytensor_noise_v_main_varsig_aniso.py
  PYTHONPATH="$PWD/scripts" uv run python testing_script_archive/<script>.py
  ```
- `.venv` still holds the old MkDocs packages. `uv run` leaves them alone, but `uv sync` would remove them, so ask first.
- macOS 27+: `_configure_macos_linker()` in the aniso script strips PyTensor's unsupported `-ld64` flag. The isotropic script does **not** have this patch.
- `performance_core_count()` uses the macOS-only `sysctl hw.perflevel0.physicalcpu` and falls back to `cpu_count()`.
- No test suite, linter config or CI.

## Testing

- Test only what could change a decision, with the pass criterion set in advance.
- Before proposing anything better, measure the current setup's error on the quantities that matter (here the `B0_phys` and `B_vec_phys` posteriors and limits) and its runtime cost.
- No micro-optimisation. Don't double the runtime for a shift that is a small fraction of the error bar.
- Stop a sweep once it can no longer change the choice.
- Test any new statistic on a case with a known answer before using it.
- Any script that produces a number Ivan will quote gets an adversarial review by a separate agent that checks by running things.
- **Likelihood or model edits:** compare log-density and gradients before and after at fixed parameter points, covering both `B⁰` signs and `rho` near 0 and 1. Report the maximum absolute difference.
- **Generator edits:** keep `solve_wc()` algebraically consistent with `wc_expr` in the model.
- **Sampling checks:** MCMC is slow (the default is 5000 tune + 5000 draws × 4 chains). Use a smoke run such as `build_and_sample(..., draws=25, tune=25, chains=2, cores=1, progressbar=False)`, and say that it only shows the code runs, not that it converges.
- **Experiments:** new diagnostic scripts go in `testing_script_archive/` and their outputs in `results/<name>/`. Both are gitignored.

## Commits

- Plain messages under Ivan's name (the configured git user): a one-line subject, body only if needed.
- No `Co-Authored-By` or AI attribution lines.
- Few commits, each covering one theme. Squash local work before it is pushed.
- Don't commit session logs, scratch files or agent notes.

## Reporting

- Few words: what happened, what's next, any decision needed. Evidence goes in files.
- Say which numbers you measured now and which you carried over.

---

# Project reference

## What the project does

Bayesian inference of Lorentz-violation (LV) parameters from superluminal jet transverse speeds (MOJAVE survey, or synthetic data). The anisotropic model fits a scalar `B⁰` and a 3-vector `B_vec` (with `||B_vec|| < 1`). These set a direction-dependent inverse light speed `wc(n̂)`, which enters a custom transverse-velocity likelihood. The isotropic model fits one scalar `q` (`wc = q + 1`).

Docs (MkDocs Material + mkdocstrings) live in `docs/` with `mkdocs.yml`. Both are **local only**: gitignored, untracked and no longer deployed.

## Layout

```
scripts/                              # all production code (flat, imported by module name)
  PyMC_Pytensor_noise_v_main_varsig_aniso.py   # MAIN: anisotropic model (B⁰, B_vec)
  PyMC_Pytensor_noise_v_main_varsig.py         # isotropic model (q)
  aniso_simulated_data_gen_v.py                # regenerate_data(): synthetic data -> generated_sources.csv
  simulationImport.py                          # importCSV(path, filetype): shared loader
  Mojave_html_to_csv.py                        # scrape MOJAVE velocity table -> mojave_cleaned.csv
  mojave_radec_scraper.py                      # scrape RA/Dec per source -> mojave_radec.csv
  mojave_radec_combiner.py                     # merge -> mojave_cleaned_radec.csv (what the models use)
reference/                            # old PyMC examples (black-box grad op), reference only, not imported
docs/, mkdocs.yml                     # LOCAL ONLY (gitignored), docs/scripts/*.md pull docstrings via mkdocstrings
mojave_*.csv                          # tracked data (root)
generated_sources.csv                 # gitignored, regenerated by the aniso script
results/                              # gitignored experiment outputs (traces .nc, summaries, audits)
testing_script_archive/               # gitignored diagnostic and experiment scripts that write to results/
CHANGELOG_aniso_bugfixes_2026-03-07.md  # UNTRACKED on purpose, never commit. History of the wc-discriminant and rho/sigmoid fixes
```

## Anisotropic model: implementation map

File: `scripts/PyMC_Pytensor_noise_v_main_varsig_aniso.py`

- **Config block (top of file):** constants edited by hand before each run. These are `DATASET`, `N_VAL`, `STEP_FRAC`, `ENABLE_STRIP_TOP_10_PERCENT`, `DRAWS`, `TUNE`, `TARGET_ACCEPT` (0.97), `CORES`, `CHAINS`, `INIT_METHOD`, `SIGNED_B0`, `B_RAW_SHELL_SD`, `REGENERATE_DATA` and `RANDOM_SEED`. Changes to the committed defaults are Ivan's decisions. The divergence fixes (`STEP_FRAC`, `B_RAW_SHELL_SD`, `N_VAL` 20→10, `TARGET_ACCEPT` 0.93→0.97) are in commit `2ea875a`.
- **`loglike(vt_stack, wc, n_val, step_frac)`** is the custom log-likelihood used by `pm.CustomDist`.
  - For each source it integrates over true `v` on a grid `vt ± n_val·σ` with step `Δv = step_frac·σ`. The defaults are σ/4 over ±10σ. A step of σ leaves ripples near kinematic edges, and windows narrower than about ±10σ change the result.
  - The grid is built with NumPy because `pt.linspace` in PyTensor 2.31 corrupts some grids above 127 points. Don't switch back.
  - It combines a folded-Gaussian kernel with `CDF_function` = C(v), which has piecewise branches for `wc < 1` / `wc ≥ 1`, `wc² + wt² < 1`, and `v < 0`.
  - It returns the **scalar** summed log-probability, with clips at `1e-12` to avoid log(0) and NaN gradients.
- **`build_and_sample(vt_with_sigma, n_hats, *, ...)`** builds the model and calls `pm.sample`. The archive scripts reuse it as an API, so keep its signature stable.
  - `Bº` uses a non-ASCII variable name in code and traces. With `signed_b0=True` (the default), `Bº ~ Normal(0, 3)`. Otherwise `TruncatedNormal(0, 3, lower=0)`.
  - `B_vec = rho · b_raw/||b_raw||`, with `b_raw ~ Normal(0, 1, shape=3)` and `rho ~ Beta(rho_alpha, rho_beta)` (default 1,1 = uniform). An isotropic `pm.Potential("b_raw_shell")` (width `b_raw_shell_sd`, default 0.1) keeps `||b_raw||` near 1 to avoid the direction funnel at the origin. It leaves the B_vec prior exactly unchanged.
  - **Folding / gauge:** the likelihood is exactly invariant under `(B⁰, B_vec) → (−B⁰, −B_vec)`. The signed sampler covers both copies. The physical results are `B0_phys = |Bº|` and `B_vec_phys = sign(Bº)·B_vec`. **Diagnostics and summaries must use `B0_phys` / `B_vec_phys`.** Raw `Bº` / `B_vec` traces are bimodal by construction. Added in commit `001c1d3` (formerly `1e86aa5`, kept on branch `backup/pre-reorder`). Evidence is in gitignored `results/reparameterization_audit/` and `results/signed_b0*/`.
  - `wc = (−B⁰·B_n + sqrt(clip(1 + B⁰² − B_n², 1e-12)))/(1 + B⁰²)`, where `B_n = n̂·B_vec`. This is the positive root for `δ = −1`. It must stay consistent with `solve_wc()` in the generator.
  - Default `initvals`: `{"Bº": 0.3, "b_raw": ones/√3, "rho": 0.5}`. These are free variables only, never Deterministics.
- **`main()`** runs load → NaN mask (vt, σ, n̂) → optional top-percentile strip → sample → `az.summary` with quartiles → divergence and tree-depth counts → Mollweide sky map → pair, trace and posterior plots. It saves `scripts/trace.png`.

## Data contracts

`importCSV(filepath, filetype)` skips the first row and returns rows `[r, theta, phi, vt, sigma, n_x, n_y, n_z]`. Downstream code indexes positionally (`sublist[3]`, `[4]`, `[5:8]`).

| filetype | file | vt / σ columns | direction |
|---|---|---|---|
| `"Simulated"` | `generated_sources.csv` | cols 3, 4 | cols 0–2 = n̂ |
| `"Mojave"` | `mojave_cleaned_radec.csv` | cols 13, 14 (`Speed (c)_val/_err`) | last two cols = RA, Dec J2000 (deg) |

- `generated_sources.csv` has **no header**. Row 0 holds the true parameters `[δ, B0, Bx, By, Bz]`, which `skiprows=1` discards. Data rows are `[n_x, n_y, n_z, v_obs, v_sigma, v_true]`. The generator's comments say `w_obs`, but the stored value is `v_obs`.
- `regenerate_data(B0=0.3, B_vec=(0.2,0.2,0.6), n_sources=1000, decfilter=True, seed=None, output_file=None)` writes to the repo root by default. `decfilter` mimics MOJAVE's southern-sky incompleteness with accept probability `2·sin(dec)+1` (0 at −30°, 1 at 0°).
- MOJAVE pipeline: `Mojave_html_to_csv.py` (writes to the root) → `mojave_radec_scraper.py` → `mojave_radec_combiner.py`. The combiner uses relative `../` paths, so run it from `scripts/`.
- The MOJAVE file has one row per jet component, so several rows per source. The model treats each row as an independent observation.

## Known inconsistencies

Report these when relevant. Do **not** fix them unasked.

- There is no paths module. Scripts build paths from `__file__`, and the combiner and RA/Dec scraper use paths relative to the working directory.
- The local docs describe the MOJAVE input as `mojave_cleaned.csv`, but the models read `mojave_cleaned_radec.csv`. The docs pipeline diagram predates the RA/Dec step.
- The isotropic script hardcodes `dataset = "generated_sources.csv"` but never regenerates it, and it lacks the macOS linker patch. It also has no clip inside its `sqrt(sum_squares − 1)`, unlike the aniso version.
- The generator writes rows even when `w_true < 0` and only prints a warning. The CHANGELOG notes this as unfixed.
- **n̂ sign convention (deferred by Ivan, don't act on it).** The research notes define v_c(d̂) as the speed of light travelling along d̂, and n̂ points Earth→source. Yet eq. (1), the generator's observation call and the model all evaluate wc at **n̂**, although light reaches Earth along −n̂.
  - Because wc(−n̂; B⁰, B) = wc(n̂; B⁰, −B), a fix only relabels B → −B. Magnitudes, limits and sampling are unchanged. The reported direction of B flips.
  - The braking call `solve_wc(v̂)` already matches the notes. It never triggers at δ = −1.
- `ENABLE_STRIP_TOP_10_PERCENT` uses the 80th percentile, so it strips the top 20%.
- The aniso grid comment says `pt.linspace` corrupts grids "with more than 127 points". The tested failure range is 129 to 255 points.
- `Mojave_html_to_csv.py` uses `pd.to_numeric(errors="ignore")` and `read_html` on a literal string. Both break under pandas 3.
- **Upgrade status** (from gitignored `results/compatibility_audit/`): PyMC 5.28.5 / PyTensor 2.38.3 with ArviZ 0.21 is the tested conservative upgrade. PyMC 6 with the default Numba backend fails strict density parity, and ArviZ 1.x breaks the `summary(stat_funcs=…)` and plot calls. Upgrades are Ivan's decision.
