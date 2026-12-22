# Research: better color for character sheets

Discovery notes, 2026-12-18. Nothing here is built. The current method is in [architecture.md](architecture.md#character-sheets) and `src/threedit/surface.py`.

## What 3dit does now

Each of 600k surface points looks up one pixel in each panel and takes a weighted average.

1. **Register.** Each panel's camera is fixed at 0°, ±90° or 180°. A 2D scale and shift fits the mesh's silhouette to the panel's mask (IoU search). A per-row horizontal stretch then lines up the outline's outer edges.
2. **Project.** Orthographic lookup, nearest pixel, with a depth test. Weight = facing² × distance inside the eroded mask.
3. **Blend.** A weighted mean of front, side and rear. The mirrored side fills only where real views are weak. Unseen points take the mean of 4 neighbors.

## Where it fails, and why

| Symptom | Root cause |
|---|---|
| A second face, doubled eyes or belts near 45° | **Averaging.** Two views that disagree by a few pixels both contribute, so features ghost. Registration cannot be perfect: the panels disagree with each other, not just with the mesh. |
| Interior features land off target | **Registration sees outlines only.** Silhouette fit and the row stretch move only edges. Eyes, buttons and belts inside the outline get no constraint. The stretch is horizontal, so vertical disagreement (a higher waist in the side view) stays. |
| Seams where front meets side | Panels differ in shading and exposure. A weighted mean turns that into a smear instead of a clean edge. |
| Soft or speckled color | Nearest-pixel lookup; JPEG and anti-aliasing noise go straight onto the surface. |
| Wrong detail on the hidden side, mud on unseen parts | Mirror assumption, and a 4-neighbor mean with no normal check. |

The biggest lever is the blend. The second is interior registration.

## Options

Ordered by value for cost. All but the last are CPU NumPy/SciPy and keep the "real pixels only" property.

### 1. Measure first: hold-one-out score (built)

`bin/score-sheet` ([development.md](development.md#scoring-sheet-color)). It compares points, not renders: each panel's projection already says which points it sees and how far to trust them. Two errors per panel: *reproduce* (all views) and *held out* (without this panel).

Baseline, pipeline 2, mean of the three panels:

| Sheet | reproduce ΔE | >10 | held out ΔE | >10 |
|---|---|---|---|---|
| Asta | 1.2 | 4% | 23.7 | 58% |
| Honey | 1.7 | 6% | 22.2 | 78% |
| Lincoln | 0.5 | 1% | 6.7 | 12% |
| Superman | 1.6 | 6% | 22.7 | 80% |

The side panel has the worst reproduce error on every sheet, which matches where the second face shows up.

Limits found while building it:

- *Reproduce* rewards any sharper blend. Facing⁸ instead of facing² took Superman from 1.6 to 0.2 while held out barely moved (22.7 to 22.2). View selection (option 2) will score near 0 by construction. It catches ghosting, not seam quality.
- *Held out* mostly measures the fill: three views 90° apart overlap only in a narrow band. It will be the useful number for options 6 and 7.
- Neither scores the 45° views, where seams and second faces actually show, because the sheet has no panel there. A seam score (color jump across view boundaries on the surface) would be the next measure if option 2 needs one.

### 2. Pick one view per region instead of averaging (biggest win)

Classic image-based texturing: Lempitsky & Ivanov 2007, Waechter et al. 2014 ("Let There Be Color!"). Each surface patch takes its color from exactly one view. A graph cut chooses the labels:

- **Data cost**: how good this view is here (facing, distance from the mask edge, depth-test confidence). The current weight already is this.
- **Smoothness cost**: a penalty where neighbors pick different views, scaled by how different the two views' colors are there. Seams then fall where views agree (a flat cloth region), not across a face.

Result: no ghosting, because nothing is averaged. A misregistered feature appears once, maybe shifted slightly, instead of twice. A mesh-face or point-kNN graph with 3–4 labels is small: alpha-expansion via PyMaxflow, or a few rounds of iterated conditional modes on the kNN graph as a no-dependency first try.

A cheaper stepping stone: sharpen the blend. Raise weights to a high power (facing⁸ instead of facing²) or soft-max them, so one view dominates everywhere except a narrow band.

**Tried and reverted (2026-12-18).** Owner's verdict from the contact sheets: after looks worse. Saved as `tmp/view-selection.patch`. It was `seams.py`: best-facing view per point, ICM with a color-aware seam cost on an 8-neighbor graph, seams feathered over 3 rings. Against pipeline 2 (same surfaces):

| Sheet | saved (pipeline 2) ΔE | selection ΔE |
|---|---|---|
| Asta | 1.2 | 0.9 |
| Honey | 1.7 | 1.3 |
| Lincoln | 0.5 | 0.4 |
| Superman | 1.6 | 1.2 |

Contact sheets show:
- Sharper faces and hair at 0° and on the back: no ghost blur.
- The second face at 45° is still there on every sheet, now a hard seam instead of a blur. At 90°, the front view owns the strip beside the nose, so pieces of the front face sit next to the profile.
- New seam stripes on plain regions where panels are lit differently (Honey's back hair). Option 3 targets these.
- ICM changed only 0.4% of labels on Superman. It cleans speckle but cannot slide a seam across a face, so the color-aware seam cost barely acts. Moving seams needs alpha-expansion (a min cut per label; SciPy's `maximum_flow` could do it without a new dependency, restricted to the overlap band).

Conclusion at the time: the second face comes from registration, not blending. Selection only decides which misplaced copy shows. Section 4a qualifies this.

### 4a. Cross-view alignment: tried and reverted (2026-12-18)

**Measured.** The front panel's colors, drawn into the side panel's pixels, were compared with the side panel itself. Block matching (normalized cross-correlation of lightness) gives confident, consistent offsets: the side panel's face sits toward the back of the head relative to where the front panel puts it. Lincoln: +12 to +14 px across the head (900 px figure), correlation rising from about 0 to 0.85. Asta: about −32 px (facing the other way, so the same direction). On Superman and Honey a single head shift is confounded by plain hair, which matches itself at any shift. Smooth optical flow (TVL1) finds near zero: the mismatch is content (hair against forehead), not a small smooth motion.

**Tried.** `align.py`: per panel, a smooth displacement field from confident blocks (median-filtered, Gaussian-smoothed, pulled toward zero without evidence), applied to the side panel and its mirror only where the front view's share of the blend is high, so the profile keeps its own outline. Fields came out at +6 to +8 px on Lincoln's head and +16, −18 px around Superman's head and neck.

**Result: worse.** Lincoln's 45° and 90° faces softened, and the beard smeared onto the cheek. On Superman the side panel's hairline moved down onto the forehead, visible even at 0°. Saved as `tmp/cross-view-alignment.patch`. Contact sheets: `tmp/baseline-v2/*-contact-alignment.png`.

**What this suggests (untested).** The offsets are real, but sliding one panel's pixels across the surface doesn't merge the two faces. The panels disagree with the mesh as much as with each other. If Hunyuan's face is deeper or flatter than either drawing, no 2D warp of a panel puts both faces in the same place. Directions left:
- Let the front panel own the face to wider angles, with a narrow soft transition to the side panel near the profile. This avoids the double face by showing one, without the hard seam of option 2.
- Fix the mismatch in 3D: adjust the mesh's face to the panels, or the panels' cameras per region. Much more work.
- Generated in-between views (option 7), which agree with the mesh by construction.

### 4b. Front panel owns the face: tried and reverted (2026-12-18)

In the head, the side panel and its mirror gave way to the front panel out to an angle around the head's axis (from positions, not normals), with a smooth handover. Swept at 50±8°, 55±8°, 60±8°, 60±12° and 70±10°. All look about the same, and worse than the blend:
- 0°: sharper faces.
- 45°: Lincoln and Superman still show two faces. The side panel's profile features sit 70–90° around the head, which the side panel owns at any of these settings.
- 90°: worse. The front panel's grazing pixels stretch over the profile (Lincoln's beard, Honey's glasses).

The two panels place the face at different angles on the mesh, and no handover angle fixes that. Saved as `tmp/front-owns-face.patch`; head sheets in `tmp/face-handover/`.

### 4c. Landmark warp: built (2026-12-18, pipeline 3)

DWPose landmarks on the front and side panels measured the second face directly. The side panel's eye lands about 4.5 cm from the front's on a photoreal sheet, and 6–17 cm on anime ones. A thin-plate spline now moves the side panel's lookup so its eyes, brow ends, mouth corners and chin land where the front panel puts them (`warp.py`). Anchor variants tried on Lincoln and Superman:

- Ear pairs dragged hair over the ear and left a pale patch there. Dropped.
- Anchors behind the ear, or a mask confining the warp to the face, pulled the ear onto the cheek. Dropped.
- Jaw pairs left a wedge of hair down the back of Superman's head at 90° and 135°. Dropped; largest shifts fell to 1.3–2% of the height.

Without jaw points Asta (anime) needs only 3.5%, so the gate sits at 2.75%, between the photoreal sheets (1.3–2%) and the anime ones (Asta 3.5%, Honey 5.3%). Two photoreal and two anime sheets is a thin basis for that line; recheck it on more sheets. "Reproduce" ΔE on a warped side panel rises (Lincoln 0.8 to 3.2), because the score compares against the unwarped panel. Judge the warp by its contact sheet.

### 4d. Upscaled panels: adopted (2026-12-18, pipeline 6)

The paint looked low-res: a panel is about 350 × 1000 px, and each of 600k points takes its nearest pixel. RealESRGAN_x4plus now upscales the three panels 4x before coloring (`upscale.py`); the alpha is resized by Lanczos and the landmarks scaled. It runs through easyupscaler's `SpandrelBackend` with spandrel-extra-arches off, since those fail to import on torch 2.16. Eyes, brows, lips and skin come out much crisper on the same points. It adds about 9 s per sheet on the M1 Max, and coloring on the larger panels about 1 s. Registration time is unchanged, since it works on a fixed-size silhouette. Shape, view finding and landmarks keep the original panels. `bin/score-sheet` scores against the upscaled panels too, so its numbers compare within a run but not with older ones.

### 3. Even out the views before blending

Fit a per-view color correction (a 3×3 matrix or per-channel gain and offset, in linear RGB) so views agree on the points they share. Solve by least squares over the overlap band, with the front view fixed. Waechter's "global seam leveling" is the fuller version: a smooth per-vertex offset field that zeroes color jumps at seams. Either one goes with option 2.

Tried and dropped (2026-12-18), twice:

- **Global matrices**, before the landmark warp. The overlap paired hair with skin, so the fits ran wild.
- **A smooth gain field**, after the warp. Fit on overlap points of matching chromaticity, Gaussian-smoothed over the surface, front fixed. Two versions:
  - relaxed to the panel's median: it darkened the whole side panel;
  - fading to no change away from the seam, per channel or brightness only: it still turned Mara's side face darker and grayer.

The overlap measures each panel's own shading: the front sees the cheek at a grazing angle, darker, and the side sees it lit. So the fit chases shading, not tone. The fix is delighting each panel first (Hunyuan3D-Paint, option 7). Saved as `tmp/lighting-match.patch`.

### 4. Register the interior, not just the outline

Options, simplest first:

- **2D thin-plate spline from contours.** Sample matching points along the mesh outline and the mask outline (arc-length, or shape context), and fit a smooth 2D warp. It handles vertical disagreement, which the row stretch cannot, and moves the interior smoothly with the outline. Still outline-only evidence, but a better model of it.
- **Cross-view photometric alignment.** Zhou & Koltun 2014 ("Color Map Optimization"): give each panel a coarse grid of control points and optimize their offsets so views agree on color where they overlap. With three orthogonal views the overlap is the ~45° band. That is exactly where the second face appears, so the evidence sits where it is needed. SciPy `least_squares` on a few hundred parameters.
- **Feature correspondence.** Match keypoints between panels (eyes, nose tip, belt buckle) through the mesh: a front-panel feature projects to a 3D point, which should land on the same feature in the side panel. DINOv2 features, already loaded for Hunyuan, can supply dense matches. This is the most robust and the most work.

### 5. Clean the lookup

- Bilinear sampling instead of `np.round`.
- **Palette snap for flat art.** Most AI sheets are cel-shaded. Cluster each panel's colors (k-means, about 16–32 colors shared across panels), label pixels by cluster, then vote labels per point. Flat regions come out clean, edge halos and JPEG noise vanish, and seams disappear wherever both views pick the same palette entry. Make it optional: painterly art would lose gradients.
- Drop ink outlines at silhouettes. A dark contour line at the panel's edge is a drawing of the silhouette, not surface paint. Erosion handles much of it; a dark-pixel test near the mask edge would handle the rest.

### 6. Better fill for unseen points

- kNN fill weighted by normal agreement (the spec asks for this; the code uses a plain 4-neighbor mean).
- Diffusion over the surface graph (harmonic fill) instead of one nearest-neighbor pass, so large gaps (cape interior, soles) get smooth color rather than speckle.
- For the hidden side: keep the mirror, but use options 2 and 3 so its seam with the real views is clean.

### 7. Generate the missing views (largest change)

Built as `--repaint`: see [spec-repaint.md](spec-repaint.md) and [plan-repaint.md](plan-repaint.md).

Multi-view diffusion conditioned on the mesh renders new views that agree with the geometry by construction, so registration problems vanish for them:

- **Hunyuan3D-Paint** (2.0 or 2.1): Tencent's texture stage, the sibling of the shape model 3dit already uses. Upstream needs a CUDA rasterizer, but community ports now run it on Apple Silicon: an MPS port of 2.1 and an MLX port (`dgrauet/Hunyuan3D-2.1-mlx`). 3dit's own projector could replace its rasterizer and baking.
- **MV-Adapter** (SDXL-based): geometry-guided multi-view generation from position and normal maps, plus a reference image. Pure diffusers, so MPS is plausible; baking would use 3dit's projector.

Trade-offs: generated pixels, not the artist's; several more GB of weights and likely minutes per sheet on MPS. Both models condition mainly on one reference image, so the sheet's own side and rear would need to stay authoritative. The best fit is a hybrid: real panels win wherever they see the surface well (option 2's data cost), and generated views fill only the 45° bands and the unseen side. That replaces the mirror and the kNN fill, the two weakest parts today.

#### Survey, 2026-12-18: what runs on the M1 Max (64 GB)

Claims below come from project READMEs and papers. The pick was run on 2026-12-22 (results under "Run" below); the rest is unverified on this machine.

**Pick: Hunyuan3D-Paint 2.1 in MLX** (`dgrauet/Hunyuan3D-2.1-mlx`, a full port numerically matched to PyTorch).
- **Mesh-aligned by construction:** it generates views from the mesh's normal and position maps. The default views are at 0/90/180/270° plus top and bottom, the sheet's own angles.
- **Several references:** the pipeline takes a list of images (`N_ref = images_vae.shape[1]`, with DINO tokens concatenated). Reference attention carries no camera pose, so front, side and rear inform identity and colors but don't pin which view gets what.
- **Cost:**
  - About 9 min for 6 views at 512 px on an M2 Pro (port README). A Swift/MLX port reports 231–344 s and about 39 GB peak.
  - Measured on the M1 Max: under 5 min (see "Run" below).
  - Weights: about 2B UNet, DINOv2-giant and RealESRGAN.
- **Use MLX, not PyTorch MPS:** without flash attention, the MPS port tops out at 6 views × 256 px (512 px would need a 67 GiB attention matrix).
- **Risks:**
  - Soft fine detail: views are made at 512 px and upscaled.
  - The PBR albedo may flatten stylized shading.
  - It always re-unwraps UVs and remeshes to about 40k faces. 3dit would sample colors from the textured mesh rather than use its UVs.

**Higher fidelity, but not on this Mac yet:**
- **Pixal3D:** multi-view texturing, TencentARC, TRELLIS.2 backbone. It projects pixel features into 3D and has dedicated posed weights for front/right/back/left. The MLX port is single-view only, and it assumes perspective cameras.
- **SUPRA-Tex:** keeps real observations fixed and completes only unseen areas, which is the hybrid we want. CUDA only (FlexGEMM, CuMesh, nvdiffrast); a port would build on `trellis2-apple`.

**Not worth it here:**
- MV-Adapter / Step1X-3D: single reference, nvdiffrast, MPS attention limit.
- TRELLIS.2 texturing: single image.
- MaterialMVP, RomanTex, UniTEX, SeqTex, TEXGen: single image, CUDA, no Mac ports.
- Paint3D, SyncMVD: older, text-driven.
- Hunyuan 2.5/3.x texture: no open weights; the four-view Hunyuan 3.1 Pro is API only.
- Meta TextureGen: no public weights.

**First experiment when we return to it:** one sheet, the Hunyuan3D-2mv mesh, the MLX port at 6 views × 512 px.
- (a) Front panel only.
- (b) Front, side and rear as references.
- (c) (b) with each real panel warped onto the generated view at its angle (landmarks or a dense matcher such as RoMa), baked in weighted by facing, and generated views filling the rest. That ends the mirrored hidden side.

Judge on contact sheets (second face at 45°, hidden side, unseen areas, fidelity to the panels) with time and peak memory.

#### Run, 2026-12-22: (a) and (b) on the Grandma sheet

Port commit `13c70e4`, 6 views × 512 px, the 3dit 0.1.2 body mesh (39,849 faces), M1 Max. Scripts and outputs are in `tmp/hy3d-paint/` (untracked).

| | (a) front reference | (b) front, side, rear |
|---|---|---|
| Diffusion | 217 s | 226 s |
| End to end | 4m42s | 4m52s |
| MLX peak memory | 15.3 GB | 29.5 GB |

- **Mesh frame:** 3dit's body loads facing the port's 0° camera as is.
- **Consistency:** one face from every angle, clean robe, hands and legs, no patches or ghosts at 45°. This is what the real-panel blend lacks.
- **Fidelity:** worse than the panels wherever a panel sees the surface. Terry cloth becomes smooth, skin turns orange, tortoiseshell frames turn dark, and the side and rear hair is grey mush with the curlers gone.
- **Several references:** the wrapper passes the diffusion only the first reference, as upstream does. Passing all three (b) pulls tones toward the sheet (paler skin, brown frames) but restores no side or rear detail, as predicted: references carry no pose.
- **Verdict:** the owner prefers it to the real-panel paint: consistency matters more than panel detail, which was weak to begin with. It is the candidate sheet painter. Losing side and rear detail is the known cost; an image-edit model could sharpen the generated views against the panels later.

## Recommendation

1. ~~Build the hold-one-out score (option 1).~~ Done: `bin/score-sheet`.
2. Replace averaging with view selection plus color leveling (options 2 and 3). This targets the second-face problem at its cause and needs no new model.
3. Add bilinear lookup, and try palette snap on cel-shaded sheets (option 5).
4. If interior misalignment still shows after that, add cross-view grid alignment (option 4, Zhou & Koltun).
5. Consider generated views (option 7) only for unseen regions, and only if the fill is still the weakest part.

Option 2 also makes the row stretch less critical, since one view owns each region. It could later be simplified or removed if the score says so.

## References

- Lempitsky, Ivanov. *Seamless Mosaicing of Image-Based Texture Maps.* CVPR 2007.
- Waechter, Moehrle, Goesele. *Let There Be Color! Large-Scale Texturing of 3D Reconstructions.* ECCV 2014. (mvs-texturing)
- Zhou, Koltun. *Color Map Optimization for 3D Reconstruction with Consumer Depth Cameras.* SIGGRAPH 2014.
- Hunyuan3D-2 / 2.1 (Tencent): shape and paint models. Apple Silicon ports: `VladimirTalyzin/hunyuan3d-2.1-mac-rocm`, `dgrauet/Hunyuan3D-2.1-mlx`.
- MV-Adapter (Huang et al., 2024): multi-view adapters for text/image-to-texture.
