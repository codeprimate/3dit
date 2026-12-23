# Implementation TODO: `--repaint-api`, a sheet's paint repaired by a hosted image model

> Superseded in 0.3.0: the flag is now `--retouch`, and it stacks on `--repaint`. See [architecture](architecture.md). This document records 0.2.0.

## Specification Reference
**Source Document**: [docs/spec-repaint-api.md](spec-repaint-api.md)
*Load the specification alongside this plan during execution. It holds the requirements, the error table, the reuse table, the prompt and the experiment's numbers.*

The experiment is in `tmp/nano-banana-retouch/` (git-ignored). `canvas.py` drew the unfold, `wrap.py` put the answer back, `drift.py` located the marks, and `result.png` is the paid answer that Phase 1 replays. They are references, not code to copy whole: their paths are fixed and their cutoffs are hard.

## Overview
- **Complexity**: Moderate. Two new modules, one more state in paint reuse, two flags.
- **Risk Level**: Medium. The method worked on one figure, through another provider. The code risk is low: nothing changes without the flag.
- **Key Dependencies**: the saved atlas (`atlas.py`), the rig (`rig.py`), OpenRouter's image endpoint, `OPENROUTER_API_KEY`. No new package.
- **Estimated Effort**: 30–60 minutes of Claude's time, most of it test runs and tuning on the replay, plus the owner's two reviews (the end of Phase 1 and Phase 4).
- **Specification Sections**: all.

## Phase Strategy
Each phase ends with `bin/test` green and the default path unchanged.

1. **Unfold and wrap.** Paint to canvas and answer to paint, with no network. Replaying the saved answer shows whether the vest and hat defects are gone, for free.
2. **The request.** The OpenRouter client, proven against a local fake server.
3. **The flags.** `--repaint-api` and `--repaint-api-model` through the CLI, on fakes. First usable result.
4. **Real requests and docs.** Three paid requests with the owner's go-ahead, then thresholds, measurements and docs.

Phases 1 and 2 do not depend on each other. If Phase 1's replay cannot pass the owner's eye, stop there: nothing has been spent.

## Progress Indicators
- 📋 **Planned** - Not started
- 🔄 **In Progress** - Currently being worked on
- ✅ **Completed** - Successfully finished
- ❌ **Blocked/Failed** - Encountered issues or dependencies
- ⏸️ **Paused** - Temporarily suspended
- 🔍 **Under Review** - Completed but needs validation

## Conventions for every task
- Follow AGENTS.md: a one-line docstring on each test naming the risk it guards; errors say how to fix them; no commits unless the owner asks, and no AI trailers in them.
- **No paid request outside Task 4.1**, and none there without the owner's go-ahead.
- **No routine test opens a connection beyond localhost.** `tests/conftest.py` gets a guard (Task 2.2).
- Settings go in `constants.py` under a `# Repaint through an API (unfold.py, repaint_api.py)` heading, named `API_PAINT_*`. `PAINT_*` and `REPAINT_*` are taken.
- Test inputs are synthetic. The owner's sheets are for manual checks and never committed.
- Lint with `bin/lint`, test with `bin/test`.

## Implementation Phases

## Phase 1: Unfold and wrap - ✅ Completed
*Incremental Goal: a painted mesh becomes a marked canvas, and a repaired canvas becomes its new paint, without the two defects of the experiment.*

### Task 1.1: The unfold - ✅ Completed
*Spec Reference: Functional Requirements (The unfold), Implementation Strategy*

- [x] 1.1.1 **Share the atlas's texel geometry** - ✅ Completed
  - *Hint*: `Atlas.__init__` already computes each texel's surface point and normal from `glb._texels`.
  - *Files*: `src/threedit/atlas.py`.
  - *Risk*: `Atlas` colors every sheet output. Its results must not move by a bit.
  - **IMPLEMENTATION PLAN**:
    - Extract `texels(mesh, size) -> Texels` with `flat`, `points`, `normals`, `faces`, `bary`. `Atlas` calls it.
  - **Testing Strategy**:
    - **Unit Testing**: the existing `test_atlas.py` passes unchanged.

- [x] 1.1.2 **Assign each texel to a panel and a pixel** - ✅ Completed
  - *Hint*: the `chains` loop in `tmp/nano-banana-retouch/canvas.py`; `rig.weights_at`; `rig.WEIGHTED` for column names.
  - *Consider*: solve bone weights at the mesh's vertices and interpolate them to texels. A limb's angle needs a reference that stays continuous past a bend: the mesh's +Z, made perpendicular to each bone.
  - *Files*: `src/threedit/unfold.py` (new), `src/threedit/constants.py`.
  - *Risk*: left and right swap silently. The character's left (+X) is on the right of a front-centered panel.
  - **IMPLEMENTATION PLAN**:
    - **Data**: `Unfold` (frozen): `canvas` (1536, 2048, 3) uint8, `xy` per texel, `trust` per texel, `marks`, `boxes`, and the source atlas.
    - **Panels**: a table in `constants.py`: name, label, joint chain, weight columns, whether to write (`hand` columns never are).
    - **Per panel**: nearest bone in the chain, distance along it, angle around it, radius. Width is the circumference at the median radius.
    - **Layout**: head and torso above, arms and legs below, at the largest single scale that fits with the marks and labels. Computed, not asserted: a wide coat must shrink the canvas's scale, not fail.
  - **Testing Strategy**:
    - **Unit Testing**: `tests/unit/test_unfold.py` on `fakes.figure_mesh()` with known joints.
    - **Test Cases**: a dot painted on the figure's left ear side lands right of the head panel's middle; a dot on the back lands at a side edge; panels and marks never overlap for a thin, a wide and a short figure.

- [x] 1.1.3 **Draw the canvas** - ✅ Completed
  - *Consider*: draw texels from the inside out, so the outermost wins; fill pinholes from the nearest drawn pixel, but only within a few pixels, so outlines stay true.
  - *Files*: `src/threedit/unfold.py`.
  - *Risk*: labels need a font on every Mac. Use Pillow's built-in one, not a system path.
  - **IMPLEMENTATION PLAN**:
    - Gray background, panels, four 19 px checker marks per panel, white labels above. Keep each panel's outline mask for the check in 1.3.1.
  - **Testing Strategy**:
    - **Test Cases**: the same input draws the same canvas twice; every mark sits on plain gray.

### Task 1.2: The wrap - ✅ Completed
*Spec Reference: Functional Requirements (Putting it on the atlas), Known defects and their rules*

- [x] 1.2.1 **Trust per texel** - ✅ Completed
  - *Consider*: three ramps multiplied: facing out from the axis, nearness to the outermost surface, and the part's share of the texel's bone weight. The third is the vest fix: those slivers are shared between arm and torso.
  - *Files*: `src/threedit/unfold.py`, `src/threedit/constants.py`.
  - *Risk*: a strict part ramp leaves a ring of old paint at every joint. The replay in 1.4 sets it.
  - **Testing Strategy**:
    - **Test Cases**: trust is 1 on the middle of a limb, 0 on a hand and on a surface hidden behind another, and falls smoothly where two parts meet.

- [x] 1.2.2 **Write the answer and tone-match the rest** - ✅ Completed
  - *Hint*: `make()` in `tmp/nano-banana-retouch/wrap.py`: median color change of the nearest written texels, fading with distance.
  - *Consider*: neighbors must face the same way, so the hat's top never takes its shift from the underside. Find them in surface space, not atlas space.
  - *Files*: `src/threedit/unfold.py`.
  - *Risk*: a large owner's paint has four times the texels. Query a thinned set of written texels.
  - **IMPLEMENTATION PLAN**:
    - `wrap(unfold, answer) -> rgb`, at the source paint's own size: `trust × answer + (1 − trust) × (old + shift)`; hands keep `old`. Empty texels copy the nearest filled one, as `glb.bake` does.
  - **Testing Strategy**:
    - **Unit Testing**: the canvas wrapped back unchanged returns the source paint within 2 levels on trusted texels away from chart edges.
    - **Test Cases**: a canvas made 20 levels redder reddens hidden texels beside it and leaves the hands exactly as they were.

### Task 1.3: The checks - ✅ Completed
*Spec Reference: Functional Requirements (Checking the answer)*

- [x] 1.3.1 **Reject an answer that would land wrong** - ✅ Completed
  - *Hint*: `ncc` in `tmp/nano-banana-retouch/drift.py`.
  - *Files*: `src/threedit/unfold.py`, `src/threedit/constants.py`.
  - *Risk*: the outline test needs the background told from gray clothing. Compare only a band around each outline.
  - **IMPLEMENTATION PLAN**:
    - `check(unfold, answer) -> float` returns the largest mark shift, for `--verbose`. It raises `JobError` with what moved, that the request was billed, and to run again for another draw.
  - **Testing Strategy**:
    - **Test Cases**: the canvas passes, resized to 2336 × 1752 and back too; a mark moved 3 px, a mark erased, a square answer and a panel shifted 10 px each fail with their own message.

### Task 1.4: Replay the paid answer - ✅ Completed
*Spec Reference: Known defects, Acceptance Criteria (cowboy)*

- [x] 1.4.1 **Tune on `result.png` until both defects are gone** - ✅ Completed
  - *Consider*: `result.png` answers the experiment's canvas, whose layout differs from the new one. Load that canvas's mapping (`cowboy-sheet-map.npz`) and test the new trust and tone match on it.
  - *Files*: a throwaway script in `tmp/nano-banana-retouch/`; settings in `constants.py`.
  - *Risk*: tuning to one figure. Keep each ramp a plain, explainable number.
  - **IMPLEMENTATION PLAN**:
    - Render front, 50°, side and rear before and after. Count vest texels that go from brown to blue: 1,691 in the experiment, close to 0 wanted. Send the owner the renders and a GLB.
  - **Result** (2026-12-22):
    - Vest: 1,692 blue texels to 5. Hat brim: no edge. A share ramp alone (as planned) left a gray patch and lost the shoulder stitching; the same-material rule replaced it.
    - The saved answer had been drawn from a `--repaint` paint, which this plan never starts from. Its original was recovered exactly by undoing `wrap.py`.
    - So the panel paint was tested too, within a $1 budget the owner set: four OpenRouter requests, $0.31. All four passed every check with marks at 0 px. The comparison is in the spec's Problem Statement.
    - Found by a test: hidden surface showed through pinholes in the canvas. Only the outer surface is drawn now. The four paid canvases were drawn before that fix.
    - `unfold` takes about 2 s and `wrap` about 5 s on the cowboy. Tests: `tests/unit/test_unfold.py`, 16.
    - Not covered by a real answer: any figure but the cowboy.

### Phase 1 Validation - 🔍 Under Review
- **Acceptance Criteria**: the round trip and every check pass; the owner accepts the replayed cowboy.
- **Testing Strategy**: `bin/test unit`, then the replay.
- **Rollback Plan**: delete `unfold.py`. `atlas.py`'s extraction can stay.

## Phase 2: The request - ✅ Completed
*Incremental Goal: `OpenRouterRepainter(model).repair(canvas, sheet)` returns the repaired image and its cost, or an error that says what to do.*

### Task 2.1: The client - ✅ Completed
*Spec Reference: Technical Constraints (Route, Key, Request body, Privacy), Edge Cases (answer table)*

- [x] 2.1.1 **Define the contract** - ✅ Completed
  - *Files*: `src/threedit/contracts.py`.
  - **IMPLEMENTATION PLAN**:
    - `Repaired(image, cost, generation_id)`; `cost` is `None` when OpenRouter reports none. `ApiRepainter` protocol: `repair(canvas, sheet) -> Repaired`.

- [x] 2.1.2 **Check the model before paying** - ✅ Completed
  - *Hint*: the default model's record lists `input_references` 0–14, `resolution`, `aspect_ratio` and `background`, for two Google providers.
  - *Files*: `src/threedit/repaint_api.py` (new).
  - *Risk*: a model's providers differ. Send an optional field only when every provider lists it; accept the model when any provider can take the request.
  - **IMPLEMENTATION PLAN**:
    - `GET .../images/models/<id>/endpoints`, without the key. Fail when the id is unknown, takes fewer than two references, or lists aspect ratios without 4:3. Once per run.

- [x] 2.1.3 **Send the request and read the answer** - ✅ Completed
  - *Hint*: `models.py` for `urllib` and `_reason`.
  - *Consider*: flatten a transparent sheet onto white before encoding: its hidden pixels hold arbitrary color. Encode PNGs from arrays, so no metadata travels.
  - *Files*: `src/threedit/repaint_api.py`, `src/threedit/constants.py`.
  - *Risk*: `urllib` follows redirects and forwards headers. Use an opener whose redirect handler refuses. Limit how much of an answer is read, and let Pillow's size guard stand.
  - **IMPLEMENTATION PLAN**:
    - **Request**: the spec's body, a 300 s timeout, the `Authorization` header built at send time and held nowhere.
    - **Answer**: `data[0].b64_json` to an RGB array; `usage.cost`; the `X-Generation-Id` header.
    - **Errors**: the spec's table, each a `JobError`. Quote at most 200 characters of the server's own message, with the key's text removed should it ever appear.
  - **Testing Strategy**: Task 2.2.

### Task 2.2: Prove it on a fake server - ✅ Completed
*Spec Reference: Acceptance Criteria (failure table, key never shown)*

- [x] 2.2.1 **Test against localhost** - ✅ Completed
  - *Hint*: `tests/cli/test_models_cache.py` tests downloads; use its server pattern.
  - *Files*: `tests/unit/test_repaint_api.py` (new), `tests/conftest.py`.
  - **IMPLEMENTATION PLAN**:
    - **Guard**: a fixture for all tests that removes `OPENROUTER_API_KEY` and points the API's URL at a closed local port. A test that forgets its fake then fails; it cannot spend money.
  - **Testing Strategy**:
    - **Test Cases**: the body holds exactly two PNGs without metadata, canvas first; the file's name appears nowhere; unlisted fields are left out; each row of the error table; a timeout; a redirect is refused and the second server sees no key; an answer with text and no image; the key is absent from every message and from the debug log.

  - **Result** (2026-12-22):
    - `tests/unit/test_repaint_api.py`, 37 tests in under 3 s, all on localhost. No paid request was made.
    - Beyond the plan: a key with a line break or a stray character is refused before use, because `http.client` quotes the whole header, key included, in its own error. A dropped connection gets the timeout's "may still be billed" message; one that never opened does not.
    - The four real answers of Phase 1 came from a throwaway script sending the same fields. This client has not made a real request yet: Task 4.1 is its first.

### Phase 2 Validation - ✅ Completed
- **Acceptance Criteria**: every row of the error table is covered; nothing left localhost.
- **Testing Strategy**: `bin/test unit`, `bin/audit` for the security lint.
- **Rollback Plan**: delete the module; nothing calls it yet.

## Phase 3: The flags - ✅ Completed
*Incremental Goal: `3dit sheet.png --repaint-api` works end to end on fakes, and never pays twice.*

### Task 3.1: Arguments - ✅ Completed
*Spec Reference: Functional Requirements (The flags), Edge Cases (no key, malformed id)*

- [x] 3.1.1 **Parse and refuse** - ✅ Completed
  - *Hint*: `REPAINT_NEEDS_SHEET` and its test.
  - *Files*: `src/threedit/cli.py`, `src/threedit/contracts.py` (`Options`), `tests/unit/test_cli_args.py`.
  - **IMPLEMENTATION PLAN**:
    - `Options.repaint_api: bool`, `Options.repaint_api_model: str`. Usage errors: both repaint flags, `--as photo`, the model without the flag, a malformed id.
    - `run` checks the key beside the MPS check, before any folder is made, and only when an input is an image.
    - Help text: what is uploaded, to whom, that it costs money, and that `--force` pays again.
  - **Testing Strategy**:
    - **Test Cases**: each usage error; the default model; no key exits 1 with no model loaded and no file written.

### Task 3.2: Reuse - ✅ Completed
*Spec Reference: Functional Requirements (Files, Reuse), Deep dive*

- [x] 3.2.1 **Tags and the `before` file** - ✅ Completed
  - *Files*: `src/threedit/atlas.py`, `src/threedit/constants.py`, `tests/unit/test_atlas.py`.
  - *Risk*: the version in the tag decides when a paint is paid for again. It is its own number, `API_PAINT_VERSION`, not `SHEET_PIPELINE_VERSION`, which changes with panel coloring.
  - **IMPLEMENTATION PLAN**:
    - `before_path(ply)`; `api_tag(model)`; `keep_before(paint, before)`: a byte copy through `paths.atomic`, so an owner's file survives exactly.
    - `keep_before` refuses to replace an untagged `before` with different bytes, unless `--force`: it may be the only copy of the owner's work.

- [x] 3.2.2 **Teach `saved_for` the new states** - ✅ Completed
  - *Hint*: `_Saved` has `mesh` and `paint`. Add `base: Path | None`, the paint a repair starts from.
  - *Consider*: with a deleted paint and a usable `before`, `saved.paint` must be true, or `sheet_or_photo` looks for panels and paints them again.
  - *Files*: `src/threedit/cli.py`, `tests/cli/test_cli_sheets.py`.
  - *Risk*: this function decides whether money is spent. Test every row.
  - **IMPLEMENTATION PLAN**:
    - Without the flag, an API tag is kept, like a repaint's.
    - With it: a matching tag is kept with no base; otherwise the base is the current paint when it is a current panel paint or the owner's, else `before` when that qualifies, else none, and the panels paint first.
    - A mesh that is replaced removes a tagged `before` and stops on an untagged one without `--force`.
  - **Testing Strategy**:
    - **Test Cases**: one test per row of the spec's reuse table, counting requests on the fake; an edited API paint counts as the owner's.

### Task 3.3: The pipeline - ✅ Completed
*Spec Reference: Functional Requirements (Pipeline, Reporting), Edge Cases (no rig, request fails)*

- [x] 3.3.1 **Repair inside `sheet_for`** - ✅ Completed
  - *Hint*: the last lines of the `if painter is not None` block already re-read the scene's colors from a new atlas.
  - *Consider*: `get_tool` needs a model file per tool, and this one has none. Pass `run` an `api_factory`, a function from model id to `ApiRepainter`, as it already takes `renderer_factory`.
  - *Files*: `src/threedit/cli.py`, `src/threedit/constants.py` (stage rows `unfold`, `request`, `wrap`), `tests/fakes.py`.
  - *Risk*: the panel paint must be on disk before the request, so a failed request loses nothing.
  - **IMPLEMENTATION PLAN**:
    - **Order**: base paint, rig, atlas saved, unfold, request, check, wrap, `before`, paint, colors re-read. `before` is written ahead of the paint: a stop between the two leaves both whole.
    - **No rig**: warn once, skip the three stages, keep the paint.
    - **Row**: `repainted by <name> · $0.08`; no cost when none is reported.
    - **Release**: the shape model is unloaded before the request, so its memory is not held through the wait.
  - **Testing Strategy**:
    - **Test Cases**: the page, the video, the scene and the body all wear the answer; a failed request exits 1 with the panel paint saved, and the next run sends one request without shaping; a rejected answer changes no file; Ctrl-C during the request leaves the paint as it was; a sheet that fails the rig gate sends nothing; a photo warns once; the stage rows in order.

- [x] 3.3.2 **Score and doctor** - ✅ Completed
  - *Consider*: `check_scene` compares hashed keys, so it cannot list every model. Read the tag from the paint beside the scene and hash that.
  - *Files*: `src/threedit/score.py`, `src/threedit/doctor.py`, their tests.
  - **IMPLEMENTATION PLAN**:
    - `doctor`: an `info` line, `OPENROUTER_API_KEY set` or `not set; only --repaint-api needs it`. Never the value.

### Phase 3 Validation - 🔍 Under Review
- **Result** (2026-12-22, ships as 0.2.0): `tests/cli/test_cli_repaint_api.py` counts requests for every row of the reuse table. 335 unit, 207 CLI and 5 environment tests pass. `bin/audit` stops only on the Pillow advisory that was there before.
  - The real CLI ran on the saved cowboy at full size, with localhost in OpenRouter's place: 32 s with the page, one request, `before` identical to the panel paint. The second run made no request.
  - An answer from Phase 1 was refused, its HEAD panel 2 px off: the CLI's rig differs a little from the script's that drew that canvas. The canvas is identical from run to run.
  - Beyond the plan: a figure that cannot be rigged keeps a `--repaint` paint instead of trading it for the panels'. A repair that replaces a paint writes its fresh base to `before` first, so a failed request leaves the current paint alone.
  - Open: `bin/test gpu` was not run; the machine was busy.
- **Acceptance Criteria**: every acceptance criterion that needs no paid request.
- **Testing Strategy**: `bin/test`, `bin/test ops`, `bin/audit`. `bin/test gpu` once, for the leftovers check.
- **Rollback Plan**: revert the `cli.py` change. API paints already on disk then count as stale, so rename `before` back first.

## Phase 4: Real requests and docs - 📋 Planned
*Incremental Goal: proven on three figures, measured and documented.*

### Task 4.1: Three paid requests - 📋 Planned
*Spec Reference: Acceptance Criteria (three sheets), Investigation Requirements*

- [ ] 4.1.1 **Run the cowboy, the influencer and the FBI agent** - 📋 Planned
  - *Consider*: ask the owner first, naming the three uploads and about $0.25 in total. Work on copies in `tmp/`, never in `skin-dev`.
  - *Risk*: a sheet larger than the cowboy's 5.8 MB may hit an upload limit. If one is refused, send it as high-quality JPEG and record that in the spec.
  - **IMPLEMENTATION PLAN**:
    - Cowboy first. Go on only if it passes. Record cost, seconds, answer size, mark shift and outline match for each.
    - Compare face landmarks on canvas and answer. If they separate real drift from redrawn texture, propose the fourth check; do not add it unasked.
    - Set the outline threshold from the three answers and the replay.
    - Send the owner a before-and-after for each, and the GLBs.

### Task 4.2: Documentation - 📋 Planned
*Spec Reference: Affected Components (docs)*

- [ ] 4.2.1 **Say what is now true** - 📋 Planned
  - *Files*: `README.md`, `docs/architecture.md`, `docs/development.md`.
  - **IMPLEMENTATION PLAN**:
    - **README**: both flags, the key, the cost, exactly what is uploaded, how to draw again, how to undo.
    - **architecture**: a paragraph after Repaint; the measurements table; "the only network call" corrected.
    - **development**: the code map; "No network but the models" and "No leftovers" gain their one exception each.
    - No changelog entry and no version change: those belong to the release.

### Phase 4 Validation - 📋 Planned
- **Acceptance Criteria**: all boxes in the spec ticked, or listed as open with the reason.
- **Testing Strategy**: `bin/test all`; the owner tries the installed tool.
- **Rollback Plan**: the flag is opt-in; `before` restores any sheet.

## Critical Considerations
- **Money**: one request per sheet per run, no retry, every reuse row tested, and tests that cannot reach OpenRouter.
- **Security**: the key lives in one function, is refused to redirects, and is tested to be absent from logs and errors.
- **Privacy**: two images leave, without name or metadata, only under the flag.
- **Performance**: the local steps add seconds; the wait is the request.
- **Cross-Phase Dependencies**: Phase 3 needs 1 and 2. Phase 4 needs 3.

## Research & Validation Completed
- **Dependencies Verified** (2026-12-22): OpenRouter lists `google/gemini-nano-banana-3` with 2K, 4:3, opaque and up to 14 references, and no seed. Cost comes back in `usage.cost`. Failed generations are documented as unbilled.
- **Patterns Identified**: tagged paints, `_Saved`, factories passed to `run`, stage rows in `constants.py`, `paths.atomic`.
- **Verified in Phase 1**: real OpenRouter requests, with a 5.8 MB sheet accepted.
- **Not verified**: any figure but the cowboy.

## Sanity Check

Spec requirements against tasks:

| Requirement | Task |
|---|---|
| Flags, usage errors, key check | 3.1.1 |
| Unfold, marks, labels | 1.1 |
| Checks on the answer | 1.3.1 |
| Wrap, hands, blending, both defects | 1.2, 1.4 |
| Route, body, model check, errors, privacy | 2.1, 2.2 |
| `before`, reuse table | 3.2 |
| Stages, no rig, failures, reporting | 3.3.1 |
| Score, doctor | 3.3.2 |
| Real sheets, thresholds, drift | 4.1 |
| Docs | 4.2 |

Corrected while checking, here and in the spec:

- The tag has its own version, so a change to panel coloring never triggers a paid repeat.
- An untagged `before` is never overwritten without `--force`.
- A transparent sheet is flattened onto white before upload.
- `score-sheet` reads the tag beside the scene, since any model may have made it.
- The replay uses the experiment's own canvas mapping: the new layout would not line up with the paid answer.
