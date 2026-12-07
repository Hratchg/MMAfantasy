# Changelog

All notable changes to this project. Each version corresponds to a git tag (`git tag -l 'v*'`). For full per-phase detail, see the linked retrospective or archived `ROADMAP.md` under `.planning/milestones/`.

The project follows a continuous-milestone format. Each milestone delivers a coherent slice of work and ends with a git tag, a retrospective, and an AUDIT-01 byte-identity proof that the canonical model files are unchanged.

---

## Unreleased

**Fixed:**
- Matchup predictions are now **order-invariant**. The raw predictor was asymmetric — swapping `fighter_a`/`fighter_b` shifted the probability by ~10 points on close fights (caused by three non-anti-symmetric style/stance features: `stance_matchup`, `a_striking_vs_b_grappling`, `a_grappling_vs_b_striking`). A new `ufc_prediction.ml.order_invariant.predict_order_invariant` wrapper averages both orderings; the CLI and API now call it, so whoever you list first no longer changes the result. The AUDIT-01-locked `predictor.py` and the model artifacts are untouched.
- **CI: pinned uv to Python 3.13** so `lxml` installs from its prebuilt wheel instead of a doomed source build (`UV_PYTHON=3.13` in `ci.yml` + `refresh-odds.yml`); also dropped the invalid `python-version` input from `setup-uv@v3` that was emitting an `Unexpected input(s)` annotation on every run.
- **Scraper resilience:** `ScraperClient` now retries the Cloudflare `520`–`524` origin-error family (e.g. `522` "Connection Timed Out") with the same backoff it already applied to `429`/`503`. A single transient `522` from BestFightOdds had been aborting the entire weekly odds refresh.
- **ufcstats title-fight flag (substrate):** the scraper inferred `fights.is_title_fight` from the event page's weight cell, which holds only the division ("Light Heavyweight"); UFCStats marks a title bout with a `belt.png` image instead. Every ufcstats fight was stored as a non-title fight (0 of 8,736), so after the Plan 28-04 dedup the training feature `is_title_fight` was constant 0. Ingest now ORs the event-page belt, the fight-detail page's belt (newly parsed into `FightDetailPage.is_title_fight`) and "Title" in either page's text; the belt matters because "UFC Superfight Championship Bout" carries it without the word "Title". `ufc scrape all` heals stored rows on re-upsert, but `scrape latest` never revisits stored events, so new `scripts/backfill_ufcstats_title_flags.py` sets the flag on existing ufcstats fights. Its evidence is cached fight-detail pages, kaggle twins (±1 day) and, with `--backend browser`, ufcstats event pages. It runs as a read-only dry run unless `--apply`, never writes kaggle rows, and is idempotent. On the live DB the dry run settles all 8,736 fights offline (3,323 by page, 5,413 by twin) and sets 490 to title, 480 of them in the 8,581-fight training corpus. UFCStats belts tournament finals (TUF / Road to UFC), so those count as title fights; kaggle-mdabbert does not (its 11 disagreements with the pages).
- **`OPS-V30-01`** — the pre-commit git hook was missing on fresh clones because setup only ran `uv sync`. `pre-commit` now ships in the dev dependency group (so `uv sync` provides it) and CONTRIBUTING.md's first-time setup documents `uv run pre-commit install`. Correctness was never at risk — the CI `pre-commit` job runs every hook on each PR — but the local AUDIT-01 guard is now reliably installable in two documented steps.

**Weekly corpus refresh through 2026-12-05 (2026-12-06):**
- First run of `refresh-corpus.yml`, after the UFCStats redesign fix (#45): Prochazka vs. Stirling (2026-11-21, 12 fights) and Adesanya vs. Kopylov (2026-12-05, 14 fights), all with BFO odds, plus a backfill of UFC 1 (1993-11-12, 8 fights), which was never in the corpus. The dedup corpus grows from 8,824 to 8,858 fights (6,800 train / 2,058 test); `debutant_seed_inputs` 1,754 → 1,762.
- The frozen `xgb_v2` stays at parity with the 10-seed dedup-refit baseline on all three slices (z 0.38 / 0.09 / −0.64) and is not re-promoted. Meta still fails its gate.
- Re-anchored `META_V22_BASELINE_BRIER` (0.2097 / 0.2179 / 0.2181) and `PLAN_29_03_RANDOM_15PCT_BRIER` (0.218111). The v22 Pitfall E drift is 0.0001, so `EXPECTED_XGB_V2_BRIER` is untouched.

**Data refresh through UFC 334 (2026-11-17):**
- Scraped the 19 UFCStats events from 2026-07-11 to 2026-11-14 (245 fights) with `ufc scrape latest --backend browser`; the plain HTTP backend hit the anti-bot page. The dedup training corpus grows from 8,581 to 8,824 fights.
- BFO fighter-profile odds for 223 of the 245 new fights, scoped to the 446 fighters on those cards. 81 new Sherdog debutant seeds (`debutant_seed_inputs` 1,673 → 1,754). Belgrade and Shanghai added to `data/venues.csv`.
- Re-ran `elo compute` + `features compute`. On the refreshed substrate the frozen `xgb_v2` stays at parity with the 10-seed dedup-refit baseline on all three slices (z 0.69 / 0.39 / 0.18), so it is not re-promoted. Meta still fails its gate and stays disabled.
- Re-anchored `META_V22_BASELINE_BRIER` (0.2057 / 0.2182 / 0.2248) and `PLAN_29_03_RANDOM_15PCT_BRIER` (0.224788). The v22 Pitfall E drift is 0.0005, inside the 0.005 tolerance, so `EXPECTED_XGB_V2_BRIER` is untouched.
- Regenerated `data/seed/ufc_corpus_v30.dump` (sha `30f57201…`, 11.28 MB, PG16 custom format), verified by a `pg_restore 16` round trip; the `test_db_seed.py` goldens moved to match.

**Weekly corpus refresh replaces the odds-only job (2026-11-17):**
- `refresh-odds.yml` could not ship anything. It seeded the dump, so odds for fights after the dump date had no fight to attach to: the 2026-11-09 run searched all 2,693 fighters for 46 minutes and matched 0 fights. Its change check diffed a gitignored CSV, and its writes went to a throwaway DB.
- New `.github/workflows/refresh-corpus.yml` runs `scripts/refresh_corpus.py`: new UFCStats events (browser backend), Sherdog seeds for the new debutants, BFO odds scoped to the fighters on the new cards, venues, `elo compute` + `features compute`, then the PG16 seed dump, sha sidecar, `test_db_seed.py` goldens and `PROVENANCE.md`. It opens a PR with the dump and a summary (new events, odds coverage, unseeded debutants, unmatched venues). Re-anchoring the gate baselines stays a manual step before merging.
- `ufc scrape odds --fighters-since YYYY-MM-DD` limits the BFO search to fighters with a UFCStats fight on or after that date.
- CI and the refresh job now run `postgres:18-alpine`. The runner's `pg_restore` moved past 16 and emits `SET transaction_timeout`, which a PG16 server rejects, so `ufc db seed` failed in CI.

**Seed dump — `SEED-REBASE-02` (2026-10-01):**
- Regenerated `data/seed/ufc_corpus_v30.dump` on the D6-B substrate (sha `d695404f…`, 11.07 MB, PG16 custom format). It now includes the `debutant_seed_inputs` table (1,673 rows), so `ufc db seed` → `elo compute` works on a fresh install without the untracked Sherdog CSV. Row-count goldens moved:
  - `elo_snapshots` 90,642 → 90,090 (no-contest skip);
  - `fight_odds` 25,812 → 26,302 (Kaggle-twin backfill);
  - `fighters` 6,846 → 6,847 (Bruno Silva split);
  - `computed_features` 28,816 → 28,815.
- Verified by a `pg_restore 16` round trip into a fresh postgres:16.

**Meta — honest re-gate after the `elo_prob` leak fix (operator decision D5, 2026-10-01):**
- Re-ran the meta gates on the D6-B `xgb_v2` with the label leak removed: `train_meta_v22` spike, `spike_noise_floor_v23`, `ufc predict gate-spike`, `compose_v23_meta` and `compose_v25_travel`. **Meta shows no honest lift.**
  - The META-V22 spike fails and is worse than the base on all slices.
  - `compose_v23_meta` lands on Path C.
  - `compose_v25_travel` lands on Path B (accuracy 0.665 < 0.70).
  - `gate-spike` lands on Path D HALT. Its output went to a scratch path, so the tracked `gate_contract_v2.3.json` is unchanged.
  - Given honest inputs, the shipped `meta_v2.joblib` scores Brier 0.2606 on the last 12 months.
  - Meta stays disabled; see `META-ENABLE-01` in KNOWN_ISSUES.md.
- Re-anchored `compose_v23_meta.META_V22_BASELINE_BRIER` (0.1326 / 0.1388 / 0.1261 → 0.2203 / 0.2245 / 0.2322) and `spike_noise_floor_v23.PLAN_29_03_RANDOM_15PCT_BRIER` (0.126097 → 0.232182). The old values were inflated by the leak. The four `test_compose_v23_*` files collect and pass again, so they are no longer on the pytest ignore list.
- `compose_v25_travel.py` still pinned the pre-July `xgb_v2` SHA and had been unable to run since July. It now pins the current one.

**Model — AUDIT-01 re-baseline of `xgb_v2` (operator decision D6-B, 2026-10-01):**
- Promoted a refit of the locked `xgb_v2` config on the substrate corrected by the September code review: `models/xgb_v2.joblib` sha256 `0b0b40…f6fecd` → `760307…5677a`. Same locked `best_params`, 72-feature space and isotonic calibration. The seed was pre-registered as 42, and the model was trained under Python 3.13 after the as-of shrinkage change, so served features match the training features. Substrate fixes since the July baseline: round-stats orientation repair, Kaggle-twin odds backfill, no-contest Elo skip, live NET/PageRank features, DB-sourced Sherdog debutant seeds (`debutant_seed_inputs`), as-of league-mean shrinkage, ufcstats title-fight flags, and the split of the merged Bruno Silva fighter record.
- Gate (`scripts/retrain_and_gate.py`, cutoff 2023-01-01, 6,792 train / 1,789 test fights): hard gate **PASS** (Brier 0.21161 ≤ 0.2202, accuracy 0.6635 ≥ 0.6391, AUC 0.7248). It is at **parity** with the 10-seed dedup-refit baseline on all three slices (|z| ≤ 1.35). On the same test set the July artifact scores Brier 0.21288 / accuracy 0.6590. This is not a measured lift: the promotion is for data hygiene, so the served model is trained on the corrected features.
- Re-anchored every live full-SHA pin (`.planning/AUDIT-01-BASELINE-SHA.txt`, `models/xgb_v2-contract.json`, `predict`/`oof` guards, `spike_noise_floor_v23`, `train_meta_v22`, `compose_v23_meta`, the sibling script guards and their tests) and `spike_noise_floor_v22.EXPECTED_XGB_V2_BRIER` (→ 0.21161). Protected files were changed with `AUDIT01_OVERRIDE=1`. Historical snapshots keep the old SHAs.
- **`meta_v2` interim relabel:** `meta_v2_meta.json::base_model_sha256` now names the new base, so the predictor's base-binding check passes. `meta_v2.joblib` is byte-unchanged (`e04454…2502a8`), but its OOF lineage is the previous base. Meta stays **disabled** (`META_DISABLED_NO_LIFT=True`) and must be retrained before `META-ENABLE-01`; this is tracked as `META-REBASE-02` in KNOWN_ISSUES.md.

**Model — AUDIT-01 re-baseline of `xgb_v2` (`RETRAIN-V31-01`, 2026-07-06):**
- Promoted the corrected-corpus `xgb_v2` candidate over the frozen artifact. `models/xgb_v2.joblib` was **deliberately re-baselined** — the AUDIT-01 byte-identity chain was intentionally broken and re-anchored: sha256 `6e7641…ba099` → `0b0b40…fecd`. Same locked `best_params` and 72-feature space, trained on a corrected substrate — the deduplicated `ufcstats` corpus (removing the 1.95× cross-source inflation), corrected implied-probability odds, BFO odds for 90/96 new fights, and Sherdog-seeded debutant Elo (1673 seeds). Note: the promoted model's probability calibration is `CalibratedClassifierCV(method="isotonic")`, where the prior frozen v2 used `method="sigmoid"` — a real characteristic change (the corrected-substrate refit selected isotonic), reflected in the Phase-26 `CALIB_00_CURRENT_STATE.json` audit and `test_calibration.py`. Gate-verified **PROMOTABLE**: hard gate PASS (Brier 0.20843 ≤ 0.2202, accuracy 0.6629 ≥ 0.6391), parity-or-better vs the dedup-refit baseline on all three slices, cross-cutoff leakage probe = 0. Prior v2 metrics (Brier 0.22062) were measured on the inflated corpus and are not a fair bar.
- Re-anchored every **live-artifact** SHA reference: `.planning/AUDIT-01-BASELINE-SHA.txt`, `models/xgb_v2-contract.json`, `predict.EXPECTED_XGB_V2_SHA`, `oof.EXPECTED_XGB_V2_SHA256`, `spike_noise_floor_v22.EXPECTED_XGB_V2_BRIER` (→ 0.20843), and the default-collected AUDIT-01 regression tests. Historical phase snapshots, frozen partner-contract snapshots, and sibling-model provenance intentionally retain the old SHA.
- **`META-REBASE-01` (resolved — retrained, not relabeled):** the `meta_v2` stacker was **retrained on the promoted base** — OOF regenerated via the new `xgb_v2` over the dedup corpus, meta refit across 5 seeds, gate **PASS** (`ship_outcome=PASS`, `stepwise_clears=True`), then promoted to `models/meta/meta_v2.joblib` (sha `77076d3b…` → `e04454…2502a8`). `base_model_sha256`, `meta_oof_parquet_sha256`, and `meta_input_distribution_hash` now genuinely reflect the new base (superseding the earlier interim relabel `2e683b9`); the Phase-34 `v2_3_slice_metrics` remeasure was re-run on the promoted stack. Re-anchored the `meta_v2` sha across the 5 `test_gate_verify_*` CLI tests, the sibling-script guards, and the partner contract. `meta_v2.joblib` is AUDIT-01 protected — promoted with `AUDIT01_OVERRIDE=1`. Meta remains **disabled** (`META_DISABLED_NO_LIFT=True`); enabling it is tracked separately as `META-ENABLE-01`.
- **`SEED-REBASE-01` (resolved):** regenerated the shipped seed dump `data/seed/ufc_corpus_v30.dump` on the promoted substrate (sha `fcd7a55c…`, 10.61 MB). Updated `data/seed/PROVENANCE.md`, the `.sha256` sidecar, and the `tests/integration/test_db_seed.py` golden row-counts (e.g. `round_stats` 68 960 → 69 684, `fights` 16 902 → 17 011). The dev DB is postgres:18 but CI seeds via `pg_restore 16`, which cannot read a pg_dump-18 archive (v1.16), so the shipped dump is produced in **PG16 custom format** (PG18 corpus bridged through a postgres:16 container); verified via a `pg_restore 16` round-trip into a fresh postgres:16 matching the goldens. A fresh `ufc db seed` now reproduces the promoted corpus.

---

## v3.0.1 — Regression Patch · 2026-06-14

Resolves the two regressions surfaced during v3.0 close before handoff to a new owner. Both fixes are small (handful of lines) and touch only non-protected files.

**Fixed:**
- `REG-V30-01` — CLI and API both defaulted to an unpromoted candidate model. The default model version is now explicitly pinned to `v2` in `src/ufc_prediction/api/v1/predict.py` (API) and `src/ufc_prediction/cli/predict.py` (CLI). `ufc predict matchup` and `POST /api/v1/predict` now succeed out of the box.
- `REG-V30-02` — `tests/integration/test_db_seed.py` now requests an ephemeral port from the OS via `socket.bind(("127.0.0.1", 0))` instead of hardcoding port `55555`, fixing the port-binding quirk on some macOS Docker Desktop installs.

No model artifacts touched; AUDIT-01 byte-identity contract preserved.

---

## v3.0 — Handoff Package · 2026-06-10

The handoff-package milestone. No new model work — package the project for delivery to a downstream technical owner.

**Shipped:**
- `docs/INSTALL.md` (293 lines) — one-page operator walkthrough from `git clone` to first prediction
- `data/seed/ufc_corpus_v30.dump` (10.42 MB pg_dump custom-format) — portable corpus snapshot committed to the repo
- `ufc db seed` + `ufc db status` CLI commands — one-step DB bootstrap
- `KNOWN_ISSUES.md` (247 lines) — per-scraper status, prediction-degradation timeline, v3.0 regressions, v3.1 queue
- `.planning/RETROSPECTIVE-v3.0.md` (143 lines)

**Known issues queued for v3.1:**
- `REG-V30-01` — `ufc predict matchup` defaults to wrong model version (workaround: `--version v2`)
- `REG-V30-02` — Integration test Docker port 55555 binding quirk on some macOS installs


---

## v2.7 — Substrate-Drift-Immune Methodology + Re-Verification · 2026-06-07

Shipped a dual-substrate gate methodology that can distinguish "candidate genuinely worse" from "measurement artifact". Re-ran the 3 v2.6.1 confound-blocked candidates (TRAVEL / REF / NET) under the new methodology — all confirmed worse than META-V22. mypy strict coverage 80.7% → 90.8%. 5 deferred items formally retired at v3.0 open.


---

## v2.6.1 — Carryover Closure Sprint · 2026-06-06

Closure sprint for v2.6 carryovers. Shipped the substrate-snapshot loader (unblocked 4 FEAT verifier runs — all confound-blocked / Path B). Shipped v1.3.0 partner contracts + TypeScript SDK codegen + CI workflow. mypy 51.7% → 80.7%. 13/16 REQs shipped; 3 deferred.


---

## v2.6 — Full Tech-Debt Drain + Gate Methodology Reset · 2026-06-03

Tech-debt drain milestone. Shipped pre-commit framework + CI gate, mypy strict pilot, ProblemDetails (RFC 7807) error wrapper, TypeScript SDK scaffold, and the substrate-drift–safe gate methodology spec + verifier (operator-approved). 27 REQs across 7 categories. AUDIT-01 chain 47-of-N → 62-of-N.


---

## v2.5 — Corpus Growth + Substrate Completion + meta_v3 Candidate · 2026-06-03

Scrape-forward corpus growth through 2026 events. BFO disambiguation root-cause fix shipped +43pp closing-odds coverage. Sherdog debutant Elo seed shipped +0.0032 Brier on debutant cohort. xgb_v3 + meta_v3 sibling candidates trained but did NOT meet promotion gate → META-V22 stays canonical. 30 REQs (29 satisfied + 1 N/A).


---

## v2.4 — Audit Remediation + Partner-Readiness Hardening · 2026-05-27

Partner-deployment hardening. Closed 12 P0 + 11 P1 external audit findings. Shipped API-key auth, rate limiting, structured logging, Sentry, `/health` + `/ready` endpoints, Dockerfile + Fly.io deploy, LICENSE + 200-word disclaimer + data-source attribution. PARTNER schema v1.2.0 additive. 34/34 REQs. Production-ready.


---

## v2.3 — Data Substrate Completion + Ship-Ready Re-Derivation · 2026-05-22

**First public partner release.** Backfilled `events.referee_id` + `events.venue_id` (770/770 ufcstats events; 41.1% of all event rows). Honest multi-seed bootstrap variance harness. Forward-stepwise composition cleared META + CALIB; REF + TRAVEL didn't add ≥0.003 Brier improvement (meta_v3 NOT promoted). PARTNER schema v1.1.0 additive trio. 25 REQs.


---

## v2.2 — Data Investment + Backlog Pull + Partner-Ready Predictor · 2026-05-17

META-V22 (`meta_v2.joblib`) promoted as the new top-of-stack blender. Partner-facing contracts locked at v1.0.0 BEFORE candidate promotion. CALIB + REF + TRAVEL stepwise composition. xgb_v2 byte-identical end-to-end. AUDIT-01 chain extends 4-of-4 → 20-of-N.


---

## v2.1 — Empirical Gate + Backlog Drain · 2026-05-11

Empirically derived promotion gate from 10-seed × 3-slice noise-floor spike. 3-of-3 META candidates gate-failed; xgb_v2 stays canonical.


---

## v2.0 — Architectural Lift (Partial) · 2026-05-03

Closed-partial. xgb_v3 measurably better than xgb_v2 but didn't clear the v2.0 binding gate → NOT promoted. NET-* features (PageRank + 2-hop SoS) measurably hurt; LIVE-only path delivered.


---

## v1.1 — BFO Integration + Dedup · 2026-05-02

BestFightOdds integration. xgb_v2 measured at Brier 0.221 / Acc 65%. Cross-source dedup.


---

## v1.0 — MVP · 2026-04-29

First working predictor. Phases 1–13. Brier 0.230 / Acc 62%.


---

## Cross-cutting invariants

A few invariants have held across the entire project history:

- **`xgb_v2.joblib` byte-identical** since v2.1. SHA-256: `6e7641109524177c2f4efe556f6e29c38baa1ea996d68fac59879f4d6a1ba099`.
- **`meta_v2.joblib` byte-identical** since v2.2. SHA-256: `77076d3b2eed79797c355195f0f76156582b4c2f9b16df923c06ae2c855f9196`.
- **AUDIT-01 chain** verifies these SHAs at every phase boundary. As of v3.0 close, the chain is 90-of-N FINAL.
- **D-18 formula gate** is LOCKED — no post-measurement renegotiation of promotion criteria.

A pre-commit hook enforces the byte-identity contract on a defined set of protected files. See [`CONTRIBUTING.md`](CONTRIBUTING.md) for details.
