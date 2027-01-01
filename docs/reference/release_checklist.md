# Release Guide & Checklist

This is the operating manual for cutting an AlloyGBM release. It is meant to be
followed top-to-bottom: every item is something we got wrong (or nearly got
wrong) on a prior release, so the checklist exists to prevent regressions in
release hygiene — not as theoretical best practice.

Treat each section as a gate. Do not skip ahead; later steps assume the earlier
gates have passed.

---

## 0. Decide What Kind Of Release This Is

Patch releases (`0.7.1 → 0.7.2`) only fix bugs, doc errors, or close
limitations explicitly queued in the previous release's "documented for the
next release" list. They do not add net-new user-facing features.

Minor releases (`0.7.x → 0.8.0`) add net-new features, change defaults, or
adjust the public API in a backward-compatible way.

Major releases (`1.0 → 2.0`) are reserved for compatibility breaks: any change
to the public Python API, the artifact format's readability guarantee, or the
determinism contract described under "Stability guarantees" below. `1.0.0`
was prepared as the first (with four deliberate default changes) but never
published, so `1.1.0` is the first stable release.

For a major release, additionally:

- [ ] Every breaking change gets its own `CHANGELOG.md` bullet under
      `### Changed (breaking)`, stating the old value, the new value, the
      measured justification, and the one-line revert.
- [ ] `README.md` "Stability" section and the `CHANGELOG.md`
      "Stability guarantees" block agree on exactly what is covered.
- [ ] Confirm the artifact-compatibility claim by loading an artifact written
      by the previous release and checking predictions still match.

Write the release type into the PR description. The type determines the
CHANGELOG style (new section vs. addendum), the announcement copy, and how
aggressively the limitations section needs editing.

---

## 1. Versioning — All The Places To Bump

Bump the version string in **every** one of these files. This is the part we
have historically missed pieces of, so keep this list authoritative and edit
it as the repo grows.

### Required version bumps (release-blocking)

- [ ] `Cargo.toml` — workspace `version = "X.Y.Z"`
- [ ] `pyproject.toml` — `version = "X.Y.Z"`
- [ ] `bindings/python/alloygbm/__init__.py` — `__version__ = "X.Y.Z"`
- [ ] `bindings/python/tests/test_module_identity.py` — the `__version__`
      assertion (it pins the value above, so it fails the suite if missed)

The Sphinx site (`docs/conf.py`) reads its version from `pyproject.toml`, so
it needs no bump.

These must all match exactly. If they drift, the publish workflow may upload
a wheel whose internal metadata claims the wrong version.

### Required content updates (release-blocking)

- [ ] `CHANGELOG.md` — turn the `## Unreleased` section into `## X.Y.Z (date)`
      and start a new empty `## Unreleased` above it. The site renders the
      changelog directly, so there is no separate release-notes page.
- [ ] Release-status notes — `README.md`, `docs/index.md`,
      `docs/user/installation.md` and `docs/limitations.md` say which version
      is on PyPI and that `main` is unreleased. Update them once the release
      is published.
- [ ] `docs/roadmap/current.md` — prepend a new `## What Shipped In X.Y.Z`
      section and update the top-of-file release-direction paragraph.
- [ ] `docs/limitations.md` — remove limitations the release fixes (the
      changelog records them) and add new known ones.

### Version-conditional updates (only if the restriction still applies)

Search the repo for the previous version string and review every hit:

```bash
git grep -n '1\.0\.0\|v1\.0\.0' \
  -- 'docs/**' 'README.md' 'CLAUDE.md' '*.toml' '*.py' '*.rs'
```

For each hit that says something like *"X is not supported in v0.7.0"* or
*"X works as of v0.7.0"*, decide:

- If the restriction still applies in the new release, bump the version to
  the current one (e.g. `0.7.0 → 0.7.1`).
- If the restriction has been lifted, remove the version reference and
  rewrite the surrounding sentence.

Common places these references live:

- Python error messages in `bindings/python/alloygbm/regressor.py`,
  `classifier.py`, `ranker.py`, `multi_label_ranker.py`
- `docs/user/*.md` parameter docs and limitation notes
- `docs/limitations.md`
- Wheel target list in `README.md` and `docs/user/installation.md`

### Documentation updates (release-blocking when shipped features change)

When a release ships net-new user-facing surface (new estimator, new
parameter, new behavior), every one of these has to be updated in lockstep.
Skipping any one of them is what made v0.7.1 docs drift.

- [ ] `README.md` — only the highlights list and the release-status note;
      details belong in the user guide.
- [ ] `docs/user/parameters.md` — every new or changed constructor parameter
      (default, allowed values, one-line meaning).
- [ ] The topic page for the feature: `defaults.md` (anything automatic),
      `data.md` (inputs, binning, categoricals), `special-modes.md` (training
      modes), `persistence.md`, `explanations.md`, `validation.md`,
      `tuning.md`, `morphboost.md`, or the estimator pages
      (`gbmregressor.md`, `gbmclassifier.md`, `gbmranker.md`). Keep one page
      per topic and link to it instead of repeating it.
- [ ] `docs/user/quickstart.md` — only for a new top-level workflow; keep
      every example runnable.
- [ ] `docs/user/benchmarks.md` — when benchmark arms or results change; date
      the results.
- [ ] `docs/api.rst` — when a public class, function or module is added.
- [ ] Build the site with warnings as errors:
      `sphinx-build -W -b html docs docs/_build/html`.
- [ ] `benchmarks/README.md` — default model arm list, scenario table

### Bookkeeping (release-blocking)

- [ ] `CLAUDE.md` — crate count, module map, artifact section list, smoke
      tests. Refresh whenever the corresponding code structure changes, not
      just on releases. But verify on every release.
- [ ] `docs/README.md` — directory map (only if directories were added or
      removed)
- [ ] `docs/roadmap/current.md` "Longer-Term Themes" — drop items that just
      shipped, replace with concrete v(N+1) follow-ups

---

## 2. Audit Pass — Stale Content Sweep

Before tagging, do a single mechanical sweep for stale phrases. These are
patterns that have outlived past releases and cause confusing user-facing
docs.

```bash
# Anything claiming a feature is rejected/unsupported should still be true.
git grep -nE \
  'rejected in this release|not yet supported|currently raises an error|currently requires|No interaction constraints|No multi-?label|warm.start.*rejected' \
  -- 'docs/**' README.md CLAUDE.md benchmarks/README.md

# Old version references that should have been bumped or removed.
git grep -nE 'v?1\.0\.0' \
  -- 'docs/**' README.md CLAUDE.md '*.toml' '*.py' '*.rs' \
  | grep -v 'archive\|CHANGELOG\|roadmap/current\.md\|docs/reviews/\|docs/benchmarks/'
```

Both queries should return zero non-historical hits. Historical hits in
`CHANGELOG.md`, `docs/roadmap/current.md`,
and anything under `docs/archive/`, `docs/reviews/`, or `docs/benchmarks/` are
expected — those are intentionally preserved release history and point-in-time
evidence reports.

---

## 3. Verify — Local

Run the full verification suite from a clean tree. Do not skip any of these.

- [ ] `cargo check --workspace`
- [ ] `cargo clippy --workspace --all-targets -- -D warnings`
- [ ] `cargo test --workspace`
- [ ] `cargo fmt --all --check`
- [ ] `maturin develop --release` (build the Python extension)
- [ ] `.venv/bin/python -m pytest bindings/python/tests/ -q`
- [ ] Smoke check every public top-level API:

```bash
.venv/bin/python -c "from alloygbm import GBMRegressor; m = GBMRegressor(n_estimators=3); m.fit([[1],[2],[3]], [1,2,3]); print(m.predict([[2]]))"
.venv/bin/python -c "from alloygbm import GBMClassifier; m = GBMClassifier(n_estimators=3); m.fit([[1],[2],[3],[4]], [0,0,1,1]); print(m.predict([[2]]))"
.venv/bin/python -c "from alloygbm import GBMRanker; m = GBMRanker(n_estimators=3); m.fit([[1],[2],[3],[4]], [0,1,0,1], group=[0,0,1,1]); print(m.predict([[2]]))"
.venv/bin/python -c "from alloygbm import MultiLabelGBMRanker; import numpy as np; m = MultiLabelGBMRanker(n_estimators=3); m.fit([[1],[2],[3],[4]], np.array([[0,1],[1,0],[0,1],[1,0]]), group=[0,0,1,1]); print(m.predict([[2]]))"
# v0.11.0 GLM regression objectives
.venv/bin/python -c "from alloygbm import GBMRegressor; m = GBMRegressor(n_estimators=5, objective='poisson'); m.fit([[1],[2],[3],[4]], [1,2,3,4]); print(m.predict([[2]]))"
.venv/bin/python -c "from alloygbm import GBMRegressor; m = GBMRegressor(n_estimators=5, objective='gamma'); m.fit([[1],[2],[3],[4]], [1.0,2.0,3.0,4.0]); print(m.predict([[2]]))"
.venv/bin/python -c "from alloygbm import GBMRegressor; m = GBMRegressor(n_estimators=5, objective='tweedie', tweedie_variance_power=1.5); m.fit([[1],[2],[3],[4]], [0.0,2.0,0.0,4.0]); print(m.predict([[2]]))"
# v0.11.0 SHAP interaction values
.venv/bin/python -c "from alloygbm import GBMRegressor; import numpy as np; rng=np.random.default_rng(0); X=rng.normal(size=(20,3)).astype(np.float32); y=(X[:,0]*X[:,1]).astype(np.float32); m=GBMRegressor(n_estimators=5); m.fit(X,y); print(np.asarray(m.shap_interaction_values(X[:3])).shape)"
# v0.12.5 PL-leaf SHAP interactions
.venv/bin/python -c "from alloygbm import GBMRegressor; import numpy as np; rng=np.random.default_rng(11); X=rng.normal(size=(40,3)).astype(np.float32); y=(X[:,0]+0.5*X[:,1]).astype(np.float32); m=GBMRegressor(n_estimators=5, leaf_model='linear', deterministic=True, seed=11); m.fit(X,y); print(np.asarray(m.shap_interaction_values(X[:3])).shape)"
# v1.0.0 version surface
.venv/bin/python -c "import alloygbm; print(alloygbm.__version__)"
# Current defaults (n_estimators="auto", dart_skip_drop=0.5, lambdarank_truncation_level=30)
.venv/bin/python -c "from alloygbm import GBMRegressor, GBMRanker; assert GBMRegressor().n_estimators == 'auto'; assert GBMRegressor().dart_skip_drop == 0.5; assert GBMRanker().lambdarank_truncation_level == 30; print('defaults ok')"
# v1.1.0 predict_from_artifact on raw values matches predict
.venv/bin/python -c "from alloygbm import GBMRegressor; import numpy as np; rng=np.random.default_rng(0); X=rng.normal(size=(200,4)); y=X[:,0]; m=GBMRegressor(n_estimators=10).fit(X,y); assert np.allclose(GBMRegressor.predict_from_artifact(m.artifact_bytes, X[:20]), m.predict(X[:20])); print('predict_from_artifact ok')"
# v1.0.0 thread control and per-node colsample
.venv/bin/python -c "from alloygbm import GBMRegressor; import numpy as np; rng=np.random.default_rng(0); X=rng.normal(size=(200,6)).astype(np.float32); y=X[:,0].astype(np.float32); a=GBMRegressor(n_estimators=10, seed=1, n_jobs=1).fit(X,y).artifact_bytes; b=GBMRegressor(n_estimators=10, seed=1, n_jobs=4).fit(X,y).artifact_bytes; assert a == b, 'n_jobs must not change results'; print('determinism across n_jobs ok')"
.venv/bin/python -c "from alloygbm import GBMRegressor; import numpy as np; rng=np.random.default_rng(0); X=rng.normal(size=(200,8)).astype(np.float32); y=X[:,0].astype(np.float32); m=GBMRegressor(n_estimators=10, colsample_bynode=0.5).fit(X,y); print('colsample_bynode:', m.predict(X[:2]))"
# v1.2.0 benchmark-orthogonal boosting
.venv/bin/python -c "from alloygbm import GBMRegressor; import numpy as np; rng=np.random.default_rng(0); X=rng.normal(size=(200,4)); eras=np.repeat(np.arange(10),20); b=X[:,0]; y=b+X[:,1]; m=GBMRegressor(n_estimators=10, benchmark_mode='both', benchmark_budget=0.0, seed=0).fit(X,y,eras=eras,benchmark=b); print('benchmark_orthogonal ok:', m.predict(X[:2]))"
```

Also run both quality gates before tagging:

```bash
.venv/bin/python benchmarks/mode_quality_gate.py --quick --gate
.venv/bin/python benchmarks/perf_regression_benchmark.py --quick --gate
```

If you added new top-level API in this release, add a one-liner for it here
before opening the PR.

### Fresh-env wheel install

The publish workflow does this too, but doing it locally first catches
packaging breakage before it ships.

- [ ] `maturin build --release` produces a wheel in `target/wheels/`
- [ ] Create a fresh venv outside the repo and `pip install` that wheel
- [ ] `python -c "import alloygbm; print(alloygbm.native_runtime_info())"`
- [ ] Run the 4 smoke snippets above against the installed wheel

---

## 4. Verify — CI

- [ ] Open the release PR against `main`. The branch protection rules require
      `ci.yml` to pass before merge.
- [ ] Confirm there are no `CANCELLED` (red but not failed) checks listed on
      the PR — these show up if the same workflow fires twice on push+PR. The
      `push:` trigger is restricted to `main` precisely to prevent this; if
      you see it, investigate before tagging.
- [ ] If CI flakes (macOS rustup-init has historically been flaky), do not
      tag until a clean rerun is green. Document the flake on the PR for
      future debugging.

---

## 5. Merge, Tag, Release

Order matters. Each step depends on the previous one being clean.

1. **Squash-merge the release PR into `main`.** Delete the branch.
2. **Sync local `main`:**
   ```bash
   git fetch origin main && git checkout main && git pull --ff-only
   ```
3. **Create the annotated tag** (annotated, not lightweight, so the tag
   records who cut the release and when). Pushing the tag publishes nothing
   by itself:
   ```bash
   git tag -a vX.Y.Z -m "vX.Y.Z"
   git push origin vX.Y.Z
   ```
4. **Create the GitHub release.** Publishing the release is what starts
   `publish.yml` (see section 6). If you skip step 3, `gh release create`
   with `--target <merge commit>` creates the tag for you. Use the same content as the
   `CHANGELOG.md` section. Keep it concise — the changelog is the source of
   truth; the release notes link to it. Example:
   ```bash
   gh release create vX.Y.Z --title "vX.Y.Z" --notes "$(cat <<'EOF'
   ## Highlights
   - <new feature 1>
   - <new feature 2>

   ## Documented for vX.Y.(Z+1)
   - <known limitation 1>

   Full notes: https://github.com/LGA-Personal/AlloyGBM/blob/main/CHANGELOG.md
   EOF
   )"
   ```

---

## 6. Publish

The `publish.yml` workflow starts when the GitHub release is **published**
(`on: release: types: [published]`), not when the tag is pushed; a draft
release doesn't start it either. It builds the wheels and sdist, smoke-tests
the wheels, then uploads to PyPI through trusted publishing.

- [ ] Approve the upload. The final "Publish to PyPI" job runs in the `pypi`
      environment, which requires a reviewer's approval: open the workflow run
      in the Actions tab, choose **Review deployments**, tick `pypi`, then
      **Approve and deploy**. Until then the run shows as waiting.
- [ ] Confirm `publish.yml` ran for the release and finished green. If it fails,
      fix forward in a new patch release — never delete a published tag.
- [ ] Confirm the new version appears on PyPI:
      `pip index versions alloygbm` should list `X.Y.Z`.
- [ ] In a fresh venv outside the repo, `pip install alloygbm==X.Y.Z` and run
      the 4 smoke snippets. If install fails on a target platform, file an
      issue and decide whether to yank the release.

---

## 7. Post-Release Bookkeeping

- [ ] Confirm the Read the Docs build picked up the tag. The site footer
      should show the new version.
- [ ] If there are open issues or PRs labeled with the just-released version,
      close or relabel them.
- [ ] Open a tracking issue for any limitation marked as queued for the next
      release. This is the bridge to the next release's plan.

---

## Standing Policies

These do not change per-release, but they constrain release decisions, so
they belong in the same place.

### Wheel target policy

- macOS `arm64`: required for every public release.
- Linux `x86_64` (manylinux): required for every public release.
- Windows: deferred indefinitely. Do not publish a Windows wheel without
  explicit policy discussion first.
- macOS Intel (`x86_64`): deferred. Same gate as Windows.
- Source distribution: always built, always uploaded as a fallback.

### Linux wheel build policy

Linux wheels must be built in a `manylinux`-compatible environment. A bare
`ubuntu-latest` build is not acceptable for a public PyPI release because the
resulting wheel has system-glibc-pinned dependencies that fail on the wide
deployment matrix users actually have.

### Benchmark messaging policy

Public-facing benchmark claims live in `README.md` and `docs/user/benchmarks.md`.
They must stay honest about both strengths and weak spots — never claim
parity or dominance unless the comparative results actually support it. The
current public claim (measured for v1.0.0; full tables in
`docs/benchmarks/v1.0.0_comparison.md`):

- **Accuracy:** wins 5 of 15 curated scenarios, top-two on 11. Strongest on
  `histogram_stress`; leads `bike_sharing`, `dow_jones_financial`, and both
  ranking scenarios; trails on `panel_time_series`, `california_housing`,
  `breast_cancer`, `adult_income`. Effectively tied with all peers at
  200k-1M rows.
- **Fit speed:** the weak axis, and stated as such. LightGBM/XGBoost are
  ~3-4x faster per core on the curated suite (fixed per-round overhead
  dominates at those sizes), narrowing to ~1.3x at 200k rows and 1.5-1.8x at
  1M. Parallel scaling reaches 1.6-1.8x on 10 cores against LightGBM's
  2.5-2.8x and CatBoost's 4.0-4.2x.
- **Prediction speed:** competitive; markedly faster than LightGBM
  single-threaded.

**Fairness is part of the claim.** A benchmark number is only publishable
alongside an equal thread budget for every library, matched hyperparameters
(including `subsample_freq=1` and `num_leaves=2**max_depth` for LightGBM,
without which its bagging is silently disabled and its trees are capped at
half the peers' capacity), and a recorded environment. The harness enforces
and records all of this; see `params.fairness` in the JSON output. Do not
publish a comparison produced without it -- the pre-1.0 harness pinned peers
to one thread while AlloyGBM used every core, and every speed claim from that
era was inflated.

Do not broaden these claims unless a new benchmark run materially changes
the picture. If the picture changes, update both the README and the
benchmark guide in the same PR.

### Stability guarantees (from v1.0.0)

AlloyGBM follows semantic versioning from `1.0.0`. Covered:

- **The public Python API** — `GBMRegressor`, `GBMClassifier`, `GBMRanker`,
  `MultiLabelGBMRanker`, `alloygbm.evaluation`, `alloygbm.validation`,
  including constructor parameters, fitted attributes, and method signatures.
  Breaking changes require a major version.
- **The binary artifact format** — a `1.x` artifact stays readable by any later
  `1.x` release. Adding a new optional section is a minor-version change;
  removing one or changing an existing section's meaning is major.
- **Determinism** — a fixed `seed` with `deterministic=True` produces
  byte-identical artifacts across repeated fits and across `n_jobs` thread
  counts.

Explicitly not covered, and therefore changeable in a minor release:

- The Rust crates. They are internal implementation detail and are not
  published to crates.io.
- Exact floating-point model values across releases. Algorithmic fixes and
  optimizations may shift predictions; quality is guarded by the benchmark
  gates (`benchmarks/mode_quality_gate.py`,
  `benchmarks/perf_regression_benchmark.py`) rather than by bit-exact
  reproduction across versions.
- Parameters documented as experimental.

A parameter that cannot be honoured on some path must **raise**, never be
silently ignored — see the `colsample_bynode` multiclass rejection and the
`feature_bundling` inert-bundling warning for the two precedents.

---

## When This Guide Itself Needs To Be Updated

Update this file whenever:

- a new directory of user-facing docs is added (the "documentation updates"
  list grows)
- a new top-level Python API is added (the smoke-test list grows)
- a release fails for a reason not covered here (add a new gate)
- a wheel-target policy changes
- the CI workflow structure changes (the "Verify — CI" section needs to
  match reality)

This guide is part of the release surface. Treat doc edits to it as
release-blocking the same way you would treat a stale version pin.
