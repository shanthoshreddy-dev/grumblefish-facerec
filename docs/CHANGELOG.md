# Changes made this session

## 1. `grumblefish_webui.h` — rebuilt from scratch (was missing entirely)

Built a minimal single-page UI (`GrumblefishFaceRec/grumblefish_webui.h`,
defines `INDEX_HTML` served by `handle_root()`) covering every route the
firmware actually registers in `setup()`: `/identify`, `/enroll_add_frame`,
`/enroll_finalize`, `/enroll_reset`, `/list`, `/remove`, `/clear`, plus the
MJPEG stream on port 81 (`/stream`, referenced via `location.hostname` so it
works regardless of the device's actual IP). No external JS/CSS — the
device usually has no real internet route from the LAN, so a CDN dependency
would just be extra latency/risk for no benefit. `/enroll_add_frame`,
`/enroll_finalize`, `/enroll_reset`, `/remove`, `/clear` are behind
`server.authenticate()` in the firmware; the browser will show its own
basic-auth popup the first time one of those fires.

I could not compile this (no Arduino toolchain here) — verified by eye: raw
string literal delimiters (`R"HTMLPAGE(...)HTMLPAGE"`) match, and brace/paren
counts in the file balance.

## 2. WiFi credentials — kept as clearly-marked placeholders (did NOT add a captive portal)

Changed `WIFI_SSID`/`WIFI_PASS` from silent junk values (`"AAAAAA"` /
`"ABCDEFGH"`) to self-explanatory placeholders (`REPLACE_WITH_YOUR_WIFI_SSID`
/ `REPLACE_WITH_YOUR_WIFI_PASSWORD`), added a `#warning` at compile time if
they're untouched, and a runtime `Serial.println` warning in `setup()` if
they're still the placeholder when WiFi.begin() is about to run.

**Chose placeholders over an AP-mode/captive-portal fallback.** This is a
single hobby device you're actively re-flashing constantly during
development; re-flashing to change WiFi is not a real burden. A captive
portal means a new dependency (WiFiManager, or a hand-rolled AP+DNS server)
and a new untested failure mode layered on firmware that already has (had)
several open bugs. If this ever becomes a give-to-someone-else or
multi-device project, an AP-mode fallback would be worth adding then — but
not now.

Confirmed your note is correct: the WiFi connect loop (`t < 40`, 500ms each
= 20s) does time out and `setup()` continues regardless, so this was never
actually a hang bug — just placeholder credentials that needed to be
real/obviously-fake-looking.

## 3. Bug sweep — Python↔firmware parity (the actual ask: don't trust comments, re-derive from code)

I ran `grumblefish_extract_features.py`'s self-test (passed — feature
extraction is numerically sane, no NaNs, block_features runs at
~1.15ms/call) and diffed every constant that's supposed to match between it
and `GrumblefishFaceRec.ino` by hand. Found two real, previously
undocumented mismatches:

**3a. `MIN_SKIN_PIXELS`: firmware had `500`, Python has `400`.**
Fixed firmware to `400`. This directly changes accept/reject behavior for
borderline frames — a frame with, say, 420 skin pixels would train fine but
get rejected by the firmware's stricter old threshold. Given the very high
FRR you were seeing, this is a plausible (if partial) contributor, though I
can't quantify how much without real camera hardware.

**3b. Missing horizontal crop window in `build_canvas()` — the bigger one.**
`grumblefish_extract_features.py`'s pipeline crops the 320-wide frame to
columns 40:280 (`crop_working_frame()`, `WORK_W=240`) **before** ever running
skin-mask, centroid, or face-crop logic — anything in the excluded 40px
margins on each side never participates in face localization. The firmware
had no equivalent restriction: it computed skin count, centroid (cx,cy), and
the crop-bounds check over the **full** 320-wide frame. Two consequences:
- Skin-colored background/clothing/ears in the excluded margins could pull
  the detected face centroid to a position training never modeled.
- The crop step could pull source pixels from columns (0–40, 280–320) that
  training always treats as out of bounds (left as unset/-1).

Added `CROP_LEFT=40` / `CROP_RIGHT=280` constants and gated both the
skin/centroid tally and the crop-bounds check to that window, matching the
Python side exactly. This is a genuine train/inference mismatch — I'd treat
it as a real candidate contributor to the FRR problem alongside the PCA
dimensionality issue you'd already found, not a replacement for it.

I re-verified: `feat_global_mean`/`std`, `FEAT_DIM`, `GRID_W`/`GRID_H`,
`CELL_SIZE`, `PCA_DIM`/`EMBED_DIM`, and the weights `.bin` magic/format are
all generated dynamically by `grumblefish_train_model.py`'s `export_files()`
from `grumblefish_extract_features.py`'s own constants — those can't drift
out of sync the way hand-copied `#define`s can, so I didn't touch them.
`RECOG_THRESHOLD`/`MIN_MARGIN` in the current `.ino` (0.28f/0.05f) are stale
values from a prior training run's output, not hand-maintained — they get
overwritten by the next real training run, so left as-is.

**Everything else I checked came back clean** (no changes made):
- Enrollment outlier-rejection / centroid-similarity logic in
  `handle_enroll_finalize()` — consistent internally, no parity concerns
  (this logic is device-only, has no Python-side counterpart to drift from).
- Cache/threshold/enrollment-simulation logic in `grumblefish_train_model.py`
  and `grumblefish_analyze_thresholds.py` — both import cleanly and share
  state the way the docstrings claim.
- `grumblefish_seg_detect.py` — downloaded the real BiSeNet-ResNet18 ONNX
  weights (50.7MB from the URL already in the file's own error message) and
  ran real inference (`_get_session()`, `parse_face_classes()`,
  `parse_face_classes_batch()`) end-to-end on CPU. It worked. **Could not
  verify the CoreML/ANE provider path** — this sandbox has no Apple
  hardware, so it silently falls back to CPU-only, which is expected and
  matches the file's own documented limitation.
- `extract_casia.py`, `grumblefish_build_face_prior.py`,
  `grumblefish_fit_skin_calibration.py`, `grumblefish_seg_preprocess.py`,
  `plot_genuine_impostor_similarity.py` — all import without error; I did
  not have real CASIA-WebFace/.rec files or a real dataset to run full
  end-to-end passes against, so this is import + static review only for
  these five, not an executed run.

## What I could NOT verify (being explicit, per your instructions)

- **Firmware cannot be compiled here** — no Arduino toolchain, no ESP32
  board support package. I did a careful manual read plus a proper
  (comment/string-aware) brace/paren/bracket balance check on the full
  `.ino`, twice, before and after my edits. Both passed. I cannot rule out
  a type error, a missing symbol, or an Arduino-library-specific API misuse
  that only a real compile would surface.
- **`grumblefish_face_lda_weights_v12.h` is still absent** — this is a
  build artifact `grumblefish_train_model.py` generates from a real training
  run (it contains `feat_global_mean`/`std`, the PCA+LDA matrix header, and
  the real `RECOG_THRESHOLD`/`MIN_MARGIN` for whatever model you actually
  train). Fabricating a fake one would be actively misleading, so I didn't.
  You'll get a real one the next time you run `grumblefish_train_model.py`.
- **No real end-to-end accuracy numbers** (d', FAR/FRR) on the full
  CASIA-WebFace dataset — that still requires an actual training run on
  your Mac, same as before this session.
- **CoreML/ANE acceleration path in `grumblefish_seg_detect.py`** — real CPU
  inference verified; the CoreML provider selection code is unverified on
  real Apple hardware (none available here).

## Addendum: deeper end-to-end run (after the first pass)

Went further than import checks/self-tests for the two largest untested
files. Generated small synthetic per-identity datasets (16-20 identities,
10-12 images each, `--face-detect-method pre-cropped` so no real face is
needed to exercise the pipeline) and ran the actual scripts, not just static
review:

- `grumblefish_train_model.py` ran completely end-to-end twice (different
  synthetic datasets/seeds): dataset scan → 80/20 split → multi-worker
  feature-cache population → IncrementalPCA fit → LDA fit → threshold/margin
  sweep (simulating firmware's single-centroid enrollment) → `export_files()`.
  No crashes. Verified the two real output artifacts directly:
  - `grumblefish_weights_v12.bin` — magic `0x46535732`, `embed_dim=128`,
    `feat_dim=6400`, and exactly `128*6400*4 = 3,276,800` bytes of matrix
    data follow the header — matches `load_lda_from_sd()` in the firmware
    exactly.
  - `grumblefish_face_lda_weights_v12.h` — well-formed, `FEAT_DIM=6400`,
    dynamically derived from `grumblefish_extract_features.py`'s own
    constants as claimed.
- `grumblefish_analyze_thresholds.py` then ran against the real
  `grumblefish_embed_cache.npz` the training run produced — loaded it and
  swept threshold/margin without needing to retrain, as its own docstring
  claims.

Both runs used `--pca-chunk-size 50` with only ~14-16 identities, so the
100% FRR / degenerate-looking threshold values you'll see if you inspect the
synthetic run's output are expected — synthetic noise-based "faces" have no
real inter-class structure, this was purely to exercise the code paths
(caching, multiprocessing, PCA/LDA fit, export format), not to produce a
meaningful accuracy number. All synthetic datasets and generated caches were
deleted after verification; nothing synthetic is in this zip.

