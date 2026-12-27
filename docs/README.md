# AlloyGBM Docs

This directory holds two kinds of material:

- **Published documentation:** the user guide in `docs/user/`, plus
  `index.md`, `api.rst`, `architecture.md`, `limitations.md` and
  `changelog.md`. Sphinx (`docs/conf.py`) builds these into the site on
  Read the Docs; everything else here is excluded from the site.
- **Internal project material:** plans, reviews, benchmark write-ups and the
  archive.

## User Docs

Start with [docs/user/README.md](user/README.md).

## Internal Docs

These sections are primarily for project planning, benchmarking methodology,
and repository evolution:

- `roadmap/`
  - Current project direction and medium-term priorities.
- `benchmarks/`
  - Benchmark framing and repo-level evaluation notes.
- `ideas/`
  - Research notes, inspiration, and candidate follow-ups.
- `reference/`
  - Stable pointers into the codebase and developer-facing entry points.
  - Includes `release_checklist.md`, the operating manual for cutting a release.
- `reviews/`
  - Periodic deep-dive code reviews (design, efficiency, correctness) and the
    matching `*-resolutions.md` follow-ups recording how findings were closed.
    See `reviews/README.md` for the naming and metadata conventions.
- `archive/`
  - Legacy material from the previous planning/documentation system.
  - Includes `v0.1_plans/` with pre-v0.2.0 limitation analysis and implementation plans.
- `limitations.md`
  - Current limitations (published on the site).

If you are trying to understand the project as a maintainer, start here:

1. `docs/roadmap/current.md`
2. `benchmarks/README.md`
3. `docs/reference/README.md`

If you are working on the hosted documentation site itself, start here:

1. `.readthedocs.yaml`
2. `docs/conf.py` (which pages are published, extensions)
3. `docs/index.md` (landing page and table of contents)

Build it with `sphinx-build -W -b html docs docs/_build/html` after
`pip install -r docs/requirements.txt`.

If you are cutting a release, follow:

1. `docs/reference/release_checklist.md` (top-to-bottom — version bumps,
   doc updates, verification, tag/publish, post-release bookkeeping)
