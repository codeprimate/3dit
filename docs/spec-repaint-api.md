# Feature: `--repaint-api`, a sheet's paint repaired by a hosted image model

> Superseded in 0.3.0: the flag is now `--retouch`, and it stacks on `--repaint`. See [architecture](architecture.md). This document records 0.2.0.

Status: draft, revised with the owner's decisions of 2026-12-22. Backed by five paid answers on one sheet (the cowboy, 2026-12-22), in `tmp/nano-banana-retouch/`.

## Problem Statement

A sheet's paint carries visible errors: smears where no panel sees the surface, hard color jumps, broken belts and straps, mismatched eyes. `--repaint` removes the disagreement between panels but costs fine detail, about 9.5 minutes and a large local model.

A general image model can see these errors and knows what the figure should look like, if it is shown a picture it can read. The saved atlas is not one: the three atlases measured hold 8,700 to 14,800 charts each. The same paint **unfolded by body part** is: head, torso, arms and legs, each unrolled around its bones like a label off a can.

The experiment sent the cowboy's unfold and its sheet to Nano Banana 3 in one call:

| Measure | Result |
|---|---|
| Registration marks | 24 of 24 returned with no measurable shift |
| Eyes and nose | No measurable shift |
| Vest sides, belt, straps, chest line | Repaired |
| Texels rewritten from the result | 65%; 32% tone-matched to it; 3% (hands) untouched |
| Call time | 41 s, through Wiro |

**That canvas was drawn from a `--repaint` paint.** The panel paint was tested afterwards, through OpenRouter, against the same `--repaint` paint: same mesh, layout, prompt and sheet, two draws each.

| Measure | From the panel paint | From the `--repaint` paint |
|---|---|---|
| Color distance from the panel paint, which is copied from the sheet (median ΔE) | 2.1, 2.2 | 10.7, 12.3 |
| Color distance between the two draws | 1.5 | 3.6 |
| Seams, ghost brow, chaps, inner legs | Repaired | Blue smear stays inside the knees |
| Buckles, denim, eyes | As on the sheet | Redrawn differently each time; darker, more orange |
| Hands | Poor, as the panel paint left them | Clean |
| Hidden places: top of the brim, collar | Smears stay | Clean |
| Time before the request | Under 2 minutes | About 10 minutes more |
| Cost per request | $0.079, $0.087 | $0.065, $0.078 |

So the panel paint is the right start: `--repaint` first costs ten minutes and moves the figure away from its sheet. What it did better is only what the unfold does not show.

Goal: `--repaint-api` makes that a feature, an alternative to `--repaint`, routed through OpenRouter, without the two defects the experiment showed (see [Known defects](#known-defects-and-their-rules)).

## Requirements

### Functional Requirements

**The flags.**

| Flag | Value | Meaning |
|---|---|---|
| `--repaint-api` | none | Repair the paint with a hosted image model |
| `--repaint-api-model` | an OpenRouter model id | Which model; default `google/gemini-nano-banana-3` |

- Both apply to character sheets, in every output format. A photo ignores them with one warning line.
- **`--repaint` and `--repaint-api` are either-or.** Giving both is a usage error.
- `--as photo --repaint-api` is a usage error, and so is `--repaint-api-model` without `--repaint-api`.
- Without `--repaint-api` nothing is sent anywhere.

**What it edits.** The paint from the sheet's panels, or the owner's own paint. It never builds on a `--repaint` paint: a sheet that wears one is painted from its panels first.

**Pipeline.** Three rows join the sheet's pipeline, after `rig` and any `atlas` row:

1. `unfold`: draw the panels, marks and labels on one canvas.
2. `repaint`: one request to the image model.
3. `wrap`: check the answer, put it on the atlas, save the paint.

The scene's colors are then read from the new paint, as for any other.

**The unfold.** Six panels, from the rig's joints and bone weights:

| Panel | Axis |
|---|---|
| HEAD | neck to head end |
| TORSO | pelvis to neck |
| RIGHT ARM, LEFT ARM | shoulder, elbow, wrist, hand end |
| RIGHT LEG, LEFT LEG | hip, knee, ankle |

- A texel's row is its distance along the axis. Its column is its angle around the axis, with the front in the middle and the cut at the back.
- Where several surfaces share a pixel, the outermost is drawn.
- Each panel's width is the circumference at its median radius. All panels share one scale, the largest that fits.
- The canvas is 2048 × 1536 (4:3), flat gray. Each panel has four black-and-white marks just outside its corners and a label above it.

**The request.** Two images, in this order: the canvas, then the whole sheet. The prompt is the one in [Appendix A](#appendix-a-the-prompt), kept as a constant. It names nothing about the figure.

**Checking the answer.** The answer is resized to the canvas and every mark is located. The run rejects it when:

- its aspect ratio is not 4:3 within 1%, or
- any mark is missing, or has moved more than 2 px, or
- a panel's outline no longer matches the one sent (under 75% of the figure within 12 px of its outline stays in place; five good answers scored 88–99%).

A rejected answer fails the Job and changes no file. It was still billed, and the message says so.

**Putting it on the atlas.** Every texel gets one of three treatments:

| Texel | Color |
|---|---|
| Drawn on its panel, facing out, wholly its part's | The answer's |
| The same, where two parts meet | The answer's when it is the same material as before, else its old color |
| Not drawn, or seen at a slant | Its old color, shifted by the change in nearby written texels that face the same way |
| Hand | Its old color |

They blend into each other; there is no hard edge. Boots take the answer's color: the experiment's were better than the original.

**Files.** The result replaces `NAME.paint.png`. The paint it was made from is kept as `NAME.before.paint.png`, so nothing is lost, including the owner's own paint. That name already ends in `.paint.png`, so 3dit skips it as an input. A `before` with no 3dit tag may be the only copy of the owner's work: it is never replaced by different bytes without `--force`.

**Reuse.** The request is paid for, so 3dit never repeats one by accident. "API paint" below is a paint this flag made.

| Current paint | Run | Result |
|---|---|---|
| Panels, or the owner's | `--repaint-api` | Repaired |
| From `--repaint` | `--repaint-api` | Painted from the panels, then repaired; the repaint is replaced |
| API paint | neither flag | Kept |
| API paint, same model and settings | `--repaint-api` | Kept, no request |
| API paint, another model or settings | `--repaint-api` | Made again, from `before` |
| Deleted, `before` present | `--repaint-api` | Made again, from `before`: how to ask for another draw |
| API paint | `--repaint` | Repainted locally; the API paint is replaced |
| Any | `--force --repaint-api` | Shaped, painted and repaired anew |

A repair always starts from an unrepaired paint, so errors never build up. An output that already exists is skipped before any request, as today.

**Reporting.** The result row says `repainted by gemini-nano-banana-3` (the model id's last part) and the cost OpenRouter reports, such as `$0.08`. `--verbose` logs the model, generation id, image size and largest mark shift.

### Technical Constraints

- **Route.** `POST https://openrouter.ai/api/v1/images`, with the chosen model.
- **Any model that can edit.** Before the request, 3dit reads the model's public record (`GET /api/v1/images/models/<id>/endpoints`; free, and sent without the key). A model must accept two reference images. One that lists aspect ratios must list 4:3, or its answer could never pass the checks. Optional fields it does not list are left out. 3dit is tuned on the default model only.
- **Key.** Read from `OPENROUTER_API_KEY`. There is no flag and no config file for it. It is never logged, saved, or put in an error.
- **Request body.** `model`, `prompt` and `input_references` (two PNG data URLs) always. `resolution: "2K"`, `aspect_ratio: "4:3"` and `background: "opaque"` when the model lists them. The answer comes inline as base64, which is the default, so no copy sits behind a download link.
- **No seed.** OpenRouter's image endpoint does not list one for the default model. Each request is a new draw.
- **No new dependency.** `urllib`, as `models.py` uses. Redirects are refused: `urllib` would carry the key to the new address.
- **Privacy.** This is 3dit's first upload. Exactly two images leave the machine, re-encoded from pixels, so file name, path and metadata stay behind. A transparent sheet is flattened onto white. Nothing else is sent. No request or answer is written to disk, not even when the Job fails.
- **Cost, default model.** $0.065 to $0.087 per request, $0.077 on average over four. The image is $0.05 of it; the model's reasoning, billed as output, is most of the rest.
- **Time.** One request, with a 300 s timeout. No test may gate on it.
- **Frames.** The unfold works in the mesh frame, on the atlas's own texels. It does not touch `shape.py`, the unwrap or the UVs.

### Edge Cases & Error Handling

- **Unknown model, or one that cannot edit two images:** the Job fails before the request and names the models page. Nothing is billed.
- **A malformed model id** (anything but letters, digits and `. _ : / -`): a usage error. The id goes into a URL and the paint's tag.
- **No key:** the run stops before any work: `--repaint-api needs OPENROUTER_API_KEY; get a key at openrouter.ai/keys and export it`.
- **No rig:** there are no joints to unfold around. One warning, no request, and the outputs wear the paint as it is.
- **The request fails:** the Job fails. The mesh and the unrepaired paint are already saved, so the next run resumes at the request.

| Answer | Message says |
|---|---|
| 401 | The key was refused; check `OPENROUTER_API_KEY` |
| 402 | Out of credit, or too much in flight: add credits or wait |
| 403 | The key's spending limit is reached; raise it |
| 429, 5xx, no connection | Not finished; run again |
| No image, or a refusal | The model's own reason, shortened |

- **No automatic retry.** The owner decides whether to spend again. OpenRouter documents failed generations as unbilled.
- **Timeout:** the message says the request may still be billed.
- **Ctrl-C during the request:** exits 130. The current paint is untouched.
- **`--repaint-api` on a `.ply` input:** treated as `--repaint` treats one today.
- **`bin/score-sheet`:** refuses an API-painted scene, as it does a repainted one.

### Known defects and their rules

| Seen in the experiment | Cause | Rule |
|---|---|---|
| Blue patches on the back of the vest, by the armpits | The rig gives slivers of vest to the arm. They sit on the arm panel, and the model painted them as sleeve. 98% of the blue texels were written from the answer; none was blue on the canvas sent | Where the rig splits a texel between parts, it takes the answer only when the hue stays close to what it was. 1,692 blue texels became 5. The canvas still shows the sliver |
| Pale and dark patches on the hat brim | Brim and crown hide each other: only 49% of the hat was written, and the edge between written and not was hard | Blend over a band; tone-match by neighbors on the same side of the surface |
| Blue smear on the inner legs | The model left it in | It came from the `--repaint` paint, and does not appear when starting from the panels |
| Bad hands; smears on top of the brim and at the collar, from the panel paint | The unfold does not show these places, so the model never sees them | Open: see Investigation Requirements |
| Added pockets, snaps, boot tooling | The model invents | Accepted: consistency matters more than fidelity |

## Technical Approach

### Implementation Strategy

Two new modules, split at the network.

- **`unfold.py`** (new): pure NumPy and Pillow, no network.
  - `unfold(mesh, rgb, joints, weights) -> Unfold`: the canvas, each texel's pixel, its trust (0 to 1), and the marks and panel boxes.
  - `check(unfold, answer) -> None`: raises with the reason.
  - `wrap(unfold, answer) -> np.ndarray`: the new atlas.
- **`repaint_api.py`** (new): the request.
  - `ApiRepainter` protocol in `contracts.py`: `repair(canvas, sheet) -> Repaired` (the image, the cost, the generation id).
  - `OpenRouterRepainter(model)`: the only code that reads the key or talks to OpenRouter.

The texel-to-surface step already exists in `atlas.Atlas` and `glb._texels`. `unfold.py` uses it rather than computing it again.

Trust is a product of three ramps: how directly the texel faces out from its axis, how close it is to the outermost surface, and how much of its bone weight its part holds. Written color is `trust × answer + (1 − trust) × tone-matched old`.

Patterns to follow: lazy tool loading through `get_tool`, stage rows and settings in `constants.py`, files written through `paths.atomic`, errors that say how to fix them.

### Affected Components

- `src/threedit/cli.py`: both flags, usage text and rules, the key check in `run`, `saved_for` and `_Saved`, `sheet_stages`, `sheet_for`, the result row.
- `src/threedit/atlas.py`: the `before` path; the API paint's tag.
- `src/threedit/constants.py`: the default model, URL, canvas, thresholds, prompt, stage rows, and the tag `repaint-api/<model>/<version>`. The version is this feature's own, so a change to panel coloring never triggers a paid repeat. The tag does not start with `repaint/`, so the two are never confused.
- `src/threedit/contracts.py`: `ApiRepainter`, `Repaired`.
- `src/threedit/score.py`: names an API-painted scene, from the tag of the paint beside it: any model may have made it.
- `tests/fakes.py`: a fake API repainter.
- `tests/unit/test_unfold.py`, `tests/unit/test_repaint_api.py` (new); `tests/cli/test_cli_sheets.py`.
- `README.md`, `docs/architecture.md`, `docs/development.md`. The last two say 3dit's only network use is model downloads, which stops being true.

`3dit doctor` stays offline. It reports whether the key is set, as information, not as a failure.

### Dependencies & Integration

- OpenRouter's image endpoint and Google's model behind it. Either may change; `--repaint-api-model` is the way around a retired one.
- The rig: joints and bone weights in the mesh frame.
- The saved atlas from 0.1.8.

## Acceptance Criteria

- [ ] `3dit sheet.png --repaint-api` writes a page wearing the repaired paint, and keeps `sheet.before.paint.png`.
- [ ] Without the flag no socket is opened to OpenRouter, and outputs are unchanged.
- [ ] A second `--repaint-api` run makes no request; one with another model makes one, from `before`.
- [ ] `--repaint --repaint-api` is a usage error; so is `--repaint-api-model` alone.
- [ ] A model that takes fewer than two reference images fails before any billed request.
- [ ] A canvas returned unchanged wraps back to the same atlas, within 2 levels per channel on written texels away from chart edges.
- [ ] An answer with a mark moved 3 px, a wrong aspect ratio or a broken outline fails the Job and changes no file.
- [ ] No key: exit 1 before any model loads.
- [ ] The key appears in no log, error or file, including under `--verbose`.
- [ ] Every failure in the table gives its message, tested against a local fake server.
- [ ] An owner's own paint survives as `before`, byte for byte.
- [ ] (Built; awaiting the owner's eye.) On the cowboy, the vest's back has no blue patches and the hat brim shows no hard edge. The owner judges by eye.
- [ ] The cowboy, influencer and FBI agent each pass the checks on one real request.
- [ ] `bin/test`, `bin/lint` and `bin/audit` pass. No routine test calls OpenRouter.

## Implementation Tasks

- [ ] `unfold.py` with its round-trip test on a synthetic figure.
- [x] Trust, blending and tone match; replay the saved cowboy answer (`result.png`) until both defects are gone. This costs nothing.
- [ ] Checks: marks, aspect ratio, outline.
- [ ] `repaint_api.py` against a fake server, with the model check.
- [ ] CLI: both flags, key check, reuse table, stages, result row.
- [ ] Docs, including the network and privacy statements.
- [ ] Three real requests, one per sheet, with the owner's go-ahead. Record cost and time once.

## Risk Assessment

### Potential Issues

- **One figure, one draw.** The experiment proves it can work, not how often.
- **Drift inside a panel.** Marks and outlines can hold while a feature moves. A few patches on the head and legs measured about 10 px off. Whether that is real drift or a bad match on redrawn texture is unknown.
- **Refusals.** Google may decline sheets of real people.
- **Unusual figures.** A long robe covers the legs, and a cape or tail has no panel. Both unfold badly.

### Mitigation Strategies

- The flag is opt-in, and `before` makes every repair reversible: rename it back.
- One request per sheet per run, and never a retry, bounds the cost.
- The checks reject an answer that would land in the wrong place.

### Investigation Requirements

- Feature drift: compare face landmarks on the canvas and the answer. If they tell drift apart from redrawn texture, make it a fourth check.
- The outline threshold and the trust ramps, from the saved answer and the three real ones.
- **Views for what the unfold hides.** The canvas has room under HEAD for flat views of the hands (back and palm) and of the head from above. That would give the panel paint the one thing `--repaint` did better, without its ten minutes. Needs paid requests to prove.
- A larger scale for the head, which has room on the canvas and holds the detail people look at.
- A robe: the grandma sheet is the test case.

## Deep dive

Second-order effects, traced through the code on 2026-12-22.

**Changed the spec**

- **The rig runs before the paint is final.** `sheet_for` rigs from the painted points, then paints the atlas. The repair needs the rig, so it comes after both and the rig is not run again. The next run rigs from the repaired colors and may place joints slightly differently.
- **A fully saved sheet never finds its views.** With mesh and paint on disk, `views` is `None`. The repair therefore uses the whole sheet image, which every run has, not the panels.
- **A tag 3dit does not know reads as stale.** `saved_for` keeps only panel and repaint tags, so without a change the next plain run would replace a paid paint.
- **`before` can outlive its mesh.** It is an atlas for one set of UVs. Replacing the mesh deletes a `before` that 3dit tagged. One without a tag is the owner's, and the run stops as it does for their paint.

**Accepted, no change**

- **Shading is painted in.** The model draws soft folds and highlights, and a lit game body shades them again. `--repaint`'s albedo does not have this.
- **An API-painted scene is not reproducible.** There is no seed. The saved paint is the record.
- **`--force` can now cost money** when combined with `--repaint-api`. The usage text says so.

## Decisions

By the owner, 2026-12-22:

1. The flag is `--repaint-api`.
2. The model is an option, Nano Banana 3 by default.
3. `--repaint` and `--repaint-api` are either-or.
4. OpenRouter is the route, with `OPENROUTER_API_KEY`.

Proposed here, and standing unless the owner objects:

1. Boots take the answer's color; hands are kept.
2. A figure that cannot be rigged gets a warning and keeps its paint.
3. A rejected answer is discarded, though it cost about $0.08.
4. Either-or covers the saved paint too: `--repaint-api` never builds on a `--repaint` paint.

## Appendix A: the prompt

As sent in the experiment.

```text
Image 1 is a texture map: the painted surface of a 3D character, cut open and laid
flat. Image 2 is the character sheet showing how that character should look.

Repair the paint in Image 1 so it matches the character in Image 2. Return only the
repaired Image 1.

How to read Image 1:
- It has six labeled panels: HEAD, TORSO, RIGHT ARM, LEFT ARM, RIGHT LEG, LEFT LEG.
  Right and left are the character's own.
- Each panel is a body part unrolled like a label peeled off a can. The front is in the
  middle, the sides are to either side, and the back is at the left and right edges.
- The stretched, flattened look is correct. The face is meant to be this wide.
- The left and right edges of a panel meet on the 3D model. Paint must continue from one
  edge to the other.

Repair:
- smears, blurry patches, and streaks
- hard-edged jumps in color or brightness within one material
- paint from one part spilled onto another, such as skin on clothing
- broken or doubled details: belts, seams, stitching, buttons, straps, hair
- areas that disagree with Image 2 in color, material, or pattern

Keep exactly as they are:
- the canvas size, and every panel's position, size, and outline
- the position, size, and shape of every feature: eyes, brows, nose, mouth, ears,
  hairline, collar, pockets, buttons, buckle, cuffs
- the black-and-white registration marks, the labels, and the flat gray background
- hands and shoes
- any area that is already correct

Paint surface color only, with soft, even lighting. Add no new shadows, highlights,
outlines, or details that are not in Image 2. Do not straighten, un-stretch, or redraw
the panels as a normal figure. Do not copy any part of Image 2 into the empty background.

The result is wrapped back onto the 3D model automatically, so a feature that moves even
slightly lands in the wrong place. When repair and position conflict, keep the position.
```
