# Task #39 — review films are un-driftable (2026-11-30)

**Built on the BC-250 / CachyOS. SIM ONLY: no deploy, no restart, no rig
motion, no gripper, no push.** New files plus one paragraph in `AGENTS.md`.
No existing harness and nothing under `live/` was modified.

## What was built

| File | Role |
|---|---|
| `reports/review_baseline/manifest.json` | the accepted render path as data (`review-render/1`) |
| `reports/review_baseline/e4_home.png` | the anchor frame, 640×480, 167 738 bytes |
| `tools/review_film.py` | the only encoder: signed-off camera/fovy/rotation/resolution, one declared delta, identity gate, stills-before-films |
| `tests/test_review_render.py` | five guard tests (below) |
| `tools/task39_guard_screenshot.py` | renders the receipt PNG from the artifacts, never from typed numbers |
| `reports/task39_review_guard.png` | the screenshot Brian asked for, 1400×904, 265 720 bytes |
| `reports/task39_declared_{pose,lens,rotation}.gif` (+ `.json`) | declared-delta receipts |

### The baseline, as committed

```
camera          WRIST        env.render(camera=Camera.WRIST)
camera_source   reference
fovy_deg        47.0         (rig_profile/static.json capture.fovy_deg)
rotation        none         raw landscape frame, no console turn
resolution      640 x 480
pose            e4 | tip 120 mm | scene full (START_FEN)
reference       reports/review_baseline/e4_home.png
sha256          218fdcc0c8da70ef72ddb9f6e9decc817d7eccb43f7a9771c461360978269870
pixel sha256    9290f2948cfa40d7c03321dce96dca0131d6898904728b2df1d263a3c8ceb3f2
rig             cad_parallel, .private/gripper-assets-5y
                (pack sha d2a11f1d…, from rig_profile/static.json)
```

The pose is an IK solve (`So101Ik.solve`) from the home pose to the e4 square
centre 120 mm above the board top, on a `START_FEN` scene. It is stored in the
manifest as `pose_source` so the film's pose cannot become prose.

### Is the baseline frame reproducible? Yes — measured, two processes

```
run 1  pixels 9290f294…c8ceb3f2   png 218fdcc0…78269870   167738 bytes
run 2  pixels 9290f294…c8ceb3f2   png 218fdcc0…78269870   167738 bytes
differing pixels between runs: 0        png sha equal: true
matches manifest png sha: true          matches manifest pixel sha: true
```

Two independent processes, full scene build and settle each time, byte-identical
PNG and pixel hashes. Renderer non-determinism was therefore not a factor here;
it is stated rather than assumed, and the identity gate re-measures it on every
film.

## The identity gate and its exact refusals

Before encoding anything the tool re-renders the baseline pose and compares it
with the anchor. Measured on this build: **0 differing pixels of 307 200,
`exact=True`**.

Refusals are hard errors (exit 2); **no GIF and no still is written**. Messages
as run:

```
$ ROBOT_WRIST_FOVY=32.1445 python tools/review_film.py --step e4:120 --out /tmp/x.gif
REFUSED: ROBOT_WRIST_FOVY='32.1445' is not the reference 47.0 deg; that is
failure #4 -- declare a lens delta instead of overriding the lens.

$ python tools/review_film.py --step e4:120 --delta lens --delta mount --out /tmp/x.gif
REFUSED: --delta takes exactly one of lens|mount|rotation|pose|scene; got 2
(lens, mount). A film varies one thing so a reviewer can see what changed.

$ RIG_EXPERIMENT_LABEL=quick-look python tools/review_film.py --step e4:120 --out /tmp/x.gif
REFUSED: RIG_EXPERIMENT_LABEL is set: this process is a declared rig experiment,
so it cannot produce a reference review film.

$ python tools/review_film.py --step e4:120 --step e4:120 --delta pose --out /tmp/x.gif
REFUSED: declared delta 'pose' but every step is the same square and tip height;
there is no pose change to show.
```

And for an in-process undeclared change (the test's simulated 47°→32.14° lens):

```
REFUSED: undeclared visual change: the baseline pose now renders 286298
differing pixels of 307200 vs reports/review_baseline/e4_home.png (rendered sha
…) Refusing to encode: a film claiming 'render: baseline' must match exactly.
Restore the reference path or declare exactly one --delta
(lens|mount|rotation|pose|scene).
```

A declared delta must also report its own pixel difference and prove it applied:
`lens` and `mount` refuse if they produce 0 differing pixels, and `pose`,
`scene` and `rotation` refuse if the anchor *did* move (that would be a second,
undeclared variable). Declared films as measured:

| film | caption delta | identity diff |
|---|---|---|
| baseline stills (`e4:120`, `e4:60`) | `render: baseline` | 0 px of 307 200, exact |
| `--delta pose` | `delta: pose` | 0 px (anchor intact), 640×518 GIF, 2 frames |
| `--delta lens` | `delta: lens … 47.00->32.14 deg` | 286 298 px stated in the caption |
| `--delta mount` | `delta: mount … reference->4c` | 297 968 px stated in the caption |
| `--delta rotation` | `delta: rotation … 90 deg CW` | 0 px anchor, output 480×678 (rotated) |

The caption is burned into every frame, bottom band, and repeated in the film
manifest (`schema: review-film/1`).

## Tests, as run

`PYTHONPATH=. .venv/bin/python -m pytest tests/test_review_render.py -v`

```
============================= test session starts ==============================
collected 5 items
tests/test_review_render.py::test_baseline_manifest_matches_reference_frame PASSED [ 20%]
tests/test_review_render.py::test_baseline_film_reproduces_reference_exactly PASSED [ 40%]
tests/test_review_render.py::test_two_deltas_are_refused PASSED          [ 60%]
tests/test_review_render.py::test_undeclared_lens_change_is_refused PASSED [ 80%]
tests/test_review_render.py::test_caption_contains_the_delta_line PASSED [100%]
============================== 5 passed in 6.94s ===============================
```

5 tests, 5 passed, 0 failed.

## Screenshot

`reports/task39_review_guard.png` — 1400×904, 265 720 bytes. It contains the
manifest values and the reference SHA, the five tests with PASS/FAIL and the
count, the identity result (0 differing pixels of 307 200), a 470×352 thumbnail
of the baseline frame with its hash beneath it, and a green **PASS** banner. All
numbers were read from the manifest, the frame and the pytest run at draw time.

## What it would have caught today

- **Landscape frame while the console shows a rotated view:** the one encoder
  renders `Camera.WRIST` with `rotation: none`; a rotation is only possible by
  declaring `--delta rotation`, which prints `delta: rotation … 90 deg CW` on
  every frame — the mismatch could not have shipped silently.
- **Substitute mount hiding a jaw behind the gripper base:** callers cannot
  choose a mount; the reference mount is pinned from the rig profile, and the
  only other mount (`4c`) refuses to encode unless declared, captioned and
  measured (297 968 differing pixels against the anchor).
- **Overlay drawn from a different camera:** callers receive the frame the tool
  rendered and can only draw on it; there is no camera handle to build a second
  projection from, and a mistaken projection would have to survive a caption
  that says exactly which single variable changed.
- **Lens 47° → 32.14° with no stated delta:** the model's fovy is checked
  against the manifest before any frame (47.0 required), `ROBOT_WRIST_FOVY`
  overrides are refused by name as failure #4, and the identity gate refuses the
  first pixel that moved without a declared delta.

## `AGENTS.md` diff

```diff
@@ -121,6 +121,22 @@
   architecture or measured environment readiness changes. Physical gates remain
   independent of simulator-environment readiness.
 
+## Review films (2026-11-30)
+
+Every review film — any GIF or still sequence offered as evidence — is produced
+only by `tools/review_film.py`, whose camera (`Camera.WRIST`), source
+(`reference`), lens (47.0 deg), rotation (none) and resolution (640x480) come
+from the committed baseline `reports/review_baseline/manifest.json`; callers
+pass square/tip steps and optional overlays and cannot set any of those.
+A film varies exactly one variable, declared with
+`--delta lens|mount|rotation|pose|scene` (two is refused), and that delta is
+written into every frame's caption and into the film manifest. Before encoding,
+the tool re-renders the baseline pose and compares it with
+`reports/review_baseline/e4_home.png`: a no-delta film must be pixel-identical
+(0 differing pixels) and any undeclared visual change is refused before a file
+is written. A film without a caption delta line is not evidence — do not attach
+one and do not cite one.
+
 ## BC-250 CachyOS simulation workstation — mandatory (2026-11-15)
```

## Notes and limits

- EGL prints a harmless `EGL_NOT_INITIALIZED` traceback from MuJoCo's context
  destructor at interpreter exit; it happens after the tool's exit code is set
  and does not affect any frame or hash. The screenshot's test parser filters it.
- `--delta mount` is the one delta that rebuilds the scene; it switches the
  single module constant the scene reads at build time and restores it in a
  `finally`. It is the older 4c mount, unchanged, and it is always captioned.
- The gate proves *drift from the reference path*; it does not prove the view
  is well framed. That remains a review judgement, now with a header a reviewer
  can trust.
