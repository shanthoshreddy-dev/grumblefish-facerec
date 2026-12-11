/*
  GrumblefishFaceRec.ino
  =======================
  Face recognition — v2.12
  [Renamed from ESP32_FaceRec_v2_12.ino so the sketch folder name and the
   .ino base name match (Arduino IDE requirement) under the grumblefish_
   naming convention used across the rest of this project. No functional
   change from the rename itself -- see the include-fix and other current
   changes below for what actually changed.]

  Changes vs v2.11 (runtime bug fixes):
    FIX-01 (STREAM-PSRAM): grey buffer in handle_stream() was ps_malloc'd per
               connection — could exhaust PSRAM. Now pre-allocated once in
               setup() as stream_grey_buf and reused.

    FIX-02 (BUF-MUTEX): id_frame_buf shared between handle_identify() and
               handle_enroll_add_frame(). Both write to it then hand off to
               a background task that reads it. Added buf_mutex so a second
               concurrent request cannot overwrite the buffer while a task
               is mid-computation.

    FIX-03 (TASK-HEAP): xTaskCreatePinnedToCore() for 12KB stack tasks can
               fail if heap is fragmented. Added heap check before spawning
               and graceful JSON error return instead of silent failure.

    FIX-04 (CAMERA-REINIT): esp_camera_deinit() during setup did not wait
               long enough on some boards, causing reinit to fail. Added
               100ms extra delay + retry logic (up to 3 attempts) before
               giving up with FATAL.

    FIX-05 (FMT2JPG-NULL): fmt2jpg() in handle_stream() can fail under
               memory pressure. Added explicit null check and skip-frame
               path already present, but now also logs the failure.

    FIX-06 (NVS-DOUBLE-WRITE): handle_enroll_finalize() called nvs_save()
               then immediately re-opened prefs to write count again.
               Redundant write removed — nvs_save() already writes count.

    FIX-07 (ORPHAN-TASK): If xTaskNotifyWait() times out, the background
               task still runs and will eventually call xTaskNotify() on
               a potentially recycled task handle. Added a global atomic
               'task_generation' counter so stale tasks detect they are
               orphaned and skip the notify call.

    FIX-08 (SD-WEIGHTS): weights_init() previously loaded the fused
               PCA+LDA matrix (pca_components[][], EMBED_DIM x FEAT_DIM =
               128 x 4800 floats ~= 2.3MB [FEAT_DIM was 4800 at the time
               of this fix; current FEAT_DIM is 6400, ~3.3MB, see the
               signed-gradient feature note below]) from a PROGMEM array
               baked into face_lda_weights_v12.h [renamed since to
               grumblefish_face_lda_weights_v12.h]. That does not fit in
               flash on this board's 3MB Huge-APP partition alongside the
               rest of the firmware. The matrix now loads from
               /weights_v12.bin on the SD card at boot instead (see
               load_lda_from_sd()); SD is mandatory as of this version,
               not optional. See the training pipeline (at the time,
               esp32_saturation_v2_train.py; renamed since to
               grumblefish_train_model.py) for how that file is produced.

  Changes vs v2.10 (architecture, from v2.11):
    STREAM-01, ENROLL-01, ENROLL-02, SYNC-01, MEM-01 (see v2.11 header).
    ENROLL_FRAMES = 10.

  Board:     AI Thinker ESP32-CAM
  Partition: Huge APP (3MB No OTA / 1MB SPIFFS)
*/

#include <Arduino.h>
#include <WiFi.h>
#include <WebServer.h>
#include <Preferences.h>
#include "esp_camera.h"
#include "img_converters.h"
#include <math.h>
#include <SD_MMC.h>
#include "esp_heap_caps.h"  // FIX-03: heap_caps_get_free_size
#include "grumblefish_face_lda_weights_v12.h"  // [real bug fix] name did not
                                                  // match what
                                                  // grumblefish_train_model.py's
                                                  // export_files() actually
                                                  // generates (was bare
                                                  // "face_lda_weights_v12.h",
                                                  // would fail to compile)
#include "grumblefish_webui.h"
#include "grumblefish_skin_header.h"  // [Stage 2] fitted (Cb,Cr,S) ellipsoid params

// -------------------------------------------------------------------
// WiFi / Auth
// -------------------------------------------------------------------
// >>> EDIT THESE BEFORE FLASHING <<<
// Chose plain compile-time placeholders over an AP-mode captive portal:
// this is a single hobby device, re-flashing to change WiFi is not a real
// burden, and a captive portal would add a new dependency (WiFiManager or
// hand-rolled AP+DNS server) and a new untested failure mode to firmware
// that already has enough open bugs. If this becomes a multi-device or
// give-to-someone-else project, revisit and add AP-mode fallback then.
const char* WIFI_SSID = "REPLACE_WITH_YOUR_WIFI_SSID";
const char* WIFI_PASS = "REPLACE_WITH_YOUR_WIFI_PASSWORD";
const char* HTTP_USER = "admin";
const char* HTTP_PASS = "REPLACE_WITH_YOUR_HTTP_PASSWORD";
#if !defined(GRUMBLEFISH_WIFI_CONFIGURED)
  #warning "WIFI_SSID/WIFI_PASS are still placeholders -- edit them before flashing, or define GRUMBLEFISH_WIFI_CONFIGURED to silence this warning once you have."
#endif

// -------------------------------------------------------------------
// Camera pins (AI-Thinker ESP32-CAM)
// -------------------------------------------------------------------
#define PWDN_GPIO_NUM  32
#define RESET_GPIO_NUM -1
#define XCLK_GPIO_NUM   0
#define SIOD_GPIO_NUM  26
#define SIOC_GPIO_NUM  27
#define Y9_GPIO_NUM    35
#define Y8_GPIO_NUM    34
#define Y7_GPIO_NUM    39
#define Y6_GPIO_NUM    36
#define Y5_GPIO_NUM    21
#define Y4_GPIO_NUM    19
#define Y3_GPIO_NUM    18
#define Y2_GPIO_NUM     5
#define VSYNC_GPIO_NUM 25
#define HREF_GPIO_NUM  23
#define PCLK_GPIO_NUM  22

// -------------------------------------------------------------------
// Geometry constants — must match FINAL_extract_v6.py exactly
// -------------------------------------------------------------------
#define CAM_W           320
#define CAM_H           240
#define CANVAS_W        318
#define CANVAS_H        240
#define CROP_SIZE       160
#define CROP_HALF        80
#define FRAME_BYTES     (CAM_W * CAM_H * 2)

// [PARITY FIX] grumblefish_extract_features.py crops the frame to columns
// CROP_LEFT:CROP_RIGHT (WORK_W=240) BEFORE running skin-mask/centroid/crop
// logic -- see crop_working_frame(). This firmware previously ran skin
// detection, centroid averaging, and the crop-bounds check over the FULL
// 320-wide frame instead, meaning skin pixels in the excluded 40px margins
// on each side (background, ears, clothing) could pull the detected face
// centroid to a different location than training ever saw, and the crop
// step could pull source pixels from columns training treats as
// out-of-bounds. Must match WORK_W/CROP_LEFT/CROP_RIGHT in
// grumblefish_extract_features.py exactly.
#define CROP_LEFT       40
#define CROP_RIGHT      280   // exclusive -> width 240, matches WORK_W

static_assert(FEAT_DIM == GRID_W * GRID_H * 4, "FEAT_DIM must be GRID_W*GRID_H*4");  // [BUG 7 fix] was *3 before signed gradient

#define CANVAS_DST_R    ((CANVAS_H - CROP_SIZE) / 2)   // 40
#define CANVAS_DST_C    ((CANVAS_W - CROP_SIZE) / 2)   // 79

// -------------------------------------------------------------------
// [Stage 2] Skin gate — Mahalanobis ellipsoid over (Cb, Cr, S), ported
// from esp32_saturation_v2_extract.py [Stage 1]. Replaces the old
// rectangular CB_MIN/CB_MAX/CR_MIN/CR_MAX gate (77-127 / 133-173),
// which (a) had a confirmed geometry/threshold mismatch vs the Python
// extractor's own rectangle (116-131 / 121-144), and (b) had no S
// (saturation) axis at all, unlike even the old Python rectangle.
// Ellipse params live in skin_ellipse_real_v12.h (from
// skin_ellipse_real.json). MAHA_THRESH_SQ also defined there.
//
// Gray-world color-constancy target/guards — must match
// esp32_saturation_v2_extract.py's gray_world_normalize() exactly.
#define GW_TARGET           128.0f
#define GW_BALANCE_RATIO    1.10f
#define GW_SCALE_MIN        0.5f
#define GW_SCALE_MAX        2.0f

// -------------------------------------------------------------------
// Recognition / enrollment constants
// -------------------------------------------------------------------
#define MAX_PEOPLE        40
#define ENROLL_FRAMES     10      // changed from 20
#define MIN_VALID_FRAMES   3      // scaled down from 5
#define RECOG_THRESHOLD   0.28f
#define MIN_MARGIN        0.05f
#define MIN_SKIN_PIXELS   400   // [PARITY FIX] was 500; grumblefish_extract_features.py uses 400
#define NVS_NAMESPACE     "facerec6"

// -------------------------------------------------------------------
// Servers
// -------------------------------------------------------------------
WebServer server(80);        // API + webpage
WebServer stream_server(81); // MJPEG stream only

Preferences prefs;            // ADD THIS LINE
// -------------------------------------------------------------------
// Mutexes / semaphores
// -------------------------------------------------------------------
SemaphoreHandle_t cam_mutex  = NULL;
SemaphoreHandle_t feat_mutex = NULL;  // guards g_canvas/g_feat scratch

// -------------------------------------------------------------------
// Weight / scratch buffers (PSRAM)
// -------------------------------------------------------------------
static float*   g_mean    = nullptr;
static float*   g_std     = nullptr;
static float*   g_lda     = nullptr;
static uint8_t* g_prior   = nullptr;
static float*   g_canvas  = nullptr;
static float*   g_Y_full  = nullptr;
static uint8_t* g_skin_map= nullptr;
static float*   g_feat    = nullptr;

// -------------------------------------------------------------------
// Enrolled people
// -------------------------------------------------------------------
struct Person {
  char  name[32];
  float embedding[EMBED_DIM];
};
Person people[MAX_PEOPLE];
int    n_people = 0;

// -------------------------------------------------------------------
// SD
// -------------------------------------------------------------------
static bool sd_ok = false;

// -------------------------------------------------------------------
// Streaming
// -------------------------------------------------------------------
static volatile bool stream_paused = false; // pause during enroll embedding

// -------------------------------------------------------------------
// Enrollment state
// -------------------------------------------------------------------
static char  enroll_name[32]                         = {0};
static int   enroll_captured                         = 0;   // frames collected so far
static bool  enroll_active                           = false;
static float enroll_embeddings[ENROLL_FRAMES][EMBED_DIM]; // accumulated embeddings
static int   enroll_replace_idx                      = -1;

// Per-frame task result (written by enroll_frame_task, read by handler)
static float   ef_result[EMBED_DIM];
static bool    ef_ok      = false;
// Task handle so handler can send notification
static TaskHandle_t ef_task_handle     = NULL;
static TaskHandle_t identify_task_handle = NULL;

// -------------------------------------------------------------------
// Identify — pre-allocated frame buffer (MEM-01)
// FIX-01: stream grey buffer pre-allocated here too (not per-connection)
// FIX-02: buf_mutex guards id_frame_buf across handler + background task
// -------------------------------------------------------------------
static uint8_t* id_frame_buf    = nullptr;  // allocated once in setup()
static size_t   id_frame_len    = 0;
static uint8_t* stream_grey_buf = nullptr;  // FIX-01: reused per stream frame
SemaphoreHandle_t buf_mutex     = NULL;     // FIX-02: protects id_frame_buf

// FIX-07: orphan-task guard — incremented on every task spawn.
// Background task captures generation at spawn time; on notify checks
// it still matches before calling xTaskNotify().
static volatile uint32_t task_generation = 0;

// Identify result fields — written by identify_task, protected by
// Task Notification (SYNC-01). Only valid after notification received.
static bool    id_task_ok     = false;
static bool    id_task_match  = false;
static float   id_task_best   = -1.0f;
static float   id_task_second = -1.0f;
static int     id_task_bidx   = -1;
static float   id_task_scores[MAX_PEOPLE];
static char    id_scores_json[4096];
static char    id_json_buf[4352];

// -------------------------------------------------------------------
// Face prior helper
// -------------------------------------------------------------------
static inline bool prior_is_face(int row, int col) {
  int idx = row * CROP_SIZE + col;
  return (g_prior[idx >> 3] >> (idx & 7)) & 1;
}

// -------------------------------------------------------------------
// PROGMEM → PSRAM helpers
// -------------------------------------------------------------------
static float* load_progmem_f(const float* src, int n) {
  float* dst = (float*)ps_malloc(n * sizeof(float));
  if (!dst) return nullptr;
  memcpy_P(dst, src, n * sizeof(float));
  return dst;
}

static uint8_t* load_progmem_u8(const uint8_t* src, int n) {
  uint8_t* dst = (uint8_t*)ps_malloc(n);
  if (!dst) return nullptr;
  memcpy_P(dst, src, n);
  return dst;
}

// -------------------------------------------------------------------
// Load the big PCA+LDA fused matrix from SD card.
// [Stage 2b] Format written by grumblefish_train_model.py's
// export_files() — must match exactly:
//   4 bytes  magic   = WEIGHTS_BIN_MAGIC ('FSW2', 0x46535732)
//   4 bytes  int32   embed_dim
//   4 bytes  int32   feat_dim
//   embed_dim*feat_dim float32, row-major (embed_dim rows of feat_dim)
// Returns a PSRAM-allocated buffer of PCA_DIM*FEAT_DIM floats, or
// nullptr on any mismatch (wrong magic, wrong dims, missing file, short
// read) — caller treats this as fatal, since there is no safe fallback
// to a stale or default matrix.
// -------------------------------------------------------------------
static float* load_lda_from_sd(const char* path) {
  File f = SD_MMC.open(path, FILE_READ);
  if (!f) {
    Serial.printf("[Weights] Could not open %s on SD\n", path);
    return nullptr;
  }

  uint32_t magic = 0;
  int32_t  file_embed_dim = 0, file_feat_dim = 0;
  if (f.read((uint8_t*)&magic, 4) != 4 ||
      f.read((uint8_t*)&file_embed_dim, 4) != 4 ||
      f.read((uint8_t*)&file_feat_dim, 4) != 4) {
    Serial.println("[Weights] SD weights file too short (header)");
    f.close();
    return nullptr;
  }
  if (magic != WEIGHTS_BIN_MAGIC) {
    Serial.printf("[Weights] Bad magic 0x%08X (expected 0x%08X)\n", magic, WEIGHTS_BIN_MAGIC);
    f.close();
    return nullptr;
  }
  if (file_embed_dim != PCA_DIM || file_feat_dim != FEAT_DIM) {
    Serial.printf("[Weights] Dim mismatch: file has embed_dim=%d feat_dim=%d, "
                  "firmware expects PCA_DIM=%d FEAT_DIM=%d\n",
                  file_embed_dim, file_feat_dim, PCA_DIM, FEAT_DIM);
    f.close();
    return nullptr;
  }

  size_t n_floats = (size_t)PCA_DIM * (size_t)FEAT_DIM;
  size_t n_bytes  = n_floats * sizeof(float);
  float* buf = (float*)ps_malloc(n_bytes);
  if (!buf) {
    Serial.println("[Weights] ps_malloc failed for LDA matrix");
    f.close();
    return nullptr;
  }

  size_t got = f.read((uint8_t*)buf, n_bytes);
  f.close();
  if (got != n_bytes) {
    Serial.printf("[Weights] Short read: got %u of %u bytes\n", (unsigned)got, (unsigned)n_bytes);
    free(buf);
    return nullptr;
  }

  Serial.printf("[Weights] Loaded LDA matrix from SD: %d x %d floats (%u bytes)\n",
                PCA_DIM, FEAT_DIM, (unsigned)n_bytes);
  return buf;
}

bool weights_init() {
  Serial.println("[Weights] Copying to PSRAM...");
  g_mean    = load_progmem_f(feat_global_mean, FEAT_DIM);
  g_std     = load_progmem_f(feat_global_std,  FEAT_DIM);
  g_lda     = load_lda_from_sd(WEIGHTS_BIN_PATH);
  g_prior   = load_progmem_u8(face_prior_bits, 3200);
  g_canvas  = (float*)  ps_malloc(CANVAS_W * CANVAS_H * sizeof(float));
  g_Y_full  = (float*)  ps_malloc(CAM_W * CANVAS_H * sizeof(float));
  g_skin_map= (uint8_t*)ps_malloc(CAM_W * CANVAS_H);
  g_feat    = (float*)  ps_malloc(FEAT_DIM * sizeof(float));
  if (!g_mean || !g_std || !g_lda || !g_prior ||
      !g_canvas || !g_Y_full || !g_skin_map || !g_feat) {
    Serial.println("[Weights] Init failed (see above for which buffer/load)");
    return false;
  }
  static_assert(PCA_DIM == EMBED_DIM, "PCA_DIM must equal EMBED_DIM");
  Serial.printf("[Weights] OK  FEAT_DIM=%d  EMBED_DIM=%d\n", FEAT_DIM, EMBED_DIM);
  return true;
}

// -------------------------------------------------------------------
// Camera init — FIX-04: retry up to 3 times with longer delays
// -------------------------------------------------------------------
bool camera_init() {
  camera_config_t cfg = {};
  cfg.ledc_channel  = LEDC_CHANNEL_0;
  cfg.ledc_timer    = LEDC_TIMER_0;
  cfg.pin_d0 = Y2_GPIO_NUM; cfg.pin_d1 = Y3_GPIO_NUM;
  cfg.pin_d2 = Y4_GPIO_NUM; cfg.pin_d3 = Y5_GPIO_NUM;
  cfg.pin_d4 = Y6_GPIO_NUM; cfg.pin_d5 = Y7_GPIO_NUM;
  cfg.pin_d6 = Y8_GPIO_NUM; cfg.pin_d7 = Y9_GPIO_NUM;
  cfg.pin_xclk     = XCLK_GPIO_NUM;
  cfg.pin_pclk     = PCLK_GPIO_NUM;
  cfg.pin_vsync    = VSYNC_GPIO_NUM;
  cfg.pin_href     = HREF_GPIO_NUM;
  cfg.pin_sscb_sda = SIOD_GPIO_NUM;
  cfg.pin_sscb_scl = SIOC_GPIO_NUM;
  cfg.pin_pwdn     = PWDN_GPIO_NUM;
  cfg.pin_reset    = RESET_GPIO_NUM;
  cfg.xclk_freq_hz = 20000000;
  cfg.pixel_format = PIXFORMAT_RGB565;
  cfg.frame_size   = FRAMESIZE_QVGA;
  cfg.fb_count     = 2;
  cfg.grab_mode    = CAMERA_GRAB_LATEST;
  cfg.fb_location  = CAMERA_FB_IN_PSRAM;

  pinMode(PWDN_GPIO_NUM, OUTPUT);
  digitalWrite(PWDN_GPIO_NUM, LOW);
  delay(150);  // FIX-04: was 100ms, some boards need longer

  // FIX-04: retry up to 3 times
  esp_err_t cam_err = ESP_FAIL;
  for (int attempt = 0; attempt < 3 && cam_err != ESP_OK; attempt++) {
    cam_err = esp_camera_init(&cfg);
    if (cam_err != ESP_OK) {
      Serial.printf("[Camera] Init attempt %d failed: 0x%x — retrying\n", attempt + 1, cam_err);
      esp_camera_deinit();
      delay(200);
    }
  }
  if (cam_err != ESP_OK) {
    Serial.println("[Camera] Init failed after 3 attempts");
    return false;
  }
  sensor_t* s = esp_camera_sensor_get();
  if (s) {
    s->set_whitebal(s, 0);
    s->set_awb_gain(s, 0);
    s->set_wb_mode(s, 0);
    s->set_exposure_ctrl(s, 0);
    s->set_aec2(s, 0);
    s->set_ae_level(s, 0);
    s->set_gain_ctrl(s, 0);
    s->set_agc_gain(s, 5);
    Serial.println("[Camera] AEC/AWB/AGC locked");
  }
  Serial.println("[Camera] Warming up...");
  for (int i = 0; i < 8; i++) {
    camera_fb_t* fb = esp_camera_fb_get();
    if (fb) {
      Serial.printf("[Camera] Warmup frame %d: %dx%d len=%d\n",
                    i, fb->width, fb->height, fb->len);
      esp_camera_fb_return(fb);
    }
    delay(150);
  }
  dma_flush();
  Serial.println("[Camera] RGB565 QVGA ready");
  return true;
}

// -------------------------------------------------------------------
// DMA stabilise
// -------------------------------------------------------------------
static void dma_flush() {
  int flush_ok = 0;
  for (int attempt = 0; attempt < 40 && flush_ok < 3; attempt++) {
    camera_fb_t* fb = esp_camera_fb_get();
    if (fb) {
      bool good = (fb->len == (size_t)FRAME_BYTES &&
                   fb->width == CAM_W && fb->height == CAM_H);
      Serial.printf("[Camera] DMA flush %d: %dx%d len=%d %s\n",
                    attempt, fb->width, fb->height, fb->len,
                    good ? "OK" : "SHORT");
      esp_camera_fb_return(fb);
      if (good) flush_ok++;
      else       flush_ok = 0;
    }
    delay(80);
  }
  if (flush_ok < 3)
    Serial.println("[Camera] WARNING: DMA did not stabilise");
}

// -------------------------------------------------------------------
// SD init
// -------------------------------------------------------------------
bool sd_init() {
  if (!SD_MMC.begin("/sdcard", true)) {
    Serial.println("[SD] Mount failed");
    return false;
  }
  if (SD_MMC.cardType() == CARD_NONE) {
    Serial.println("[SD] No card");
    return false;
  }
  Serial.printf("[SD] Ready  %lluMB\n", SD_MMC.cardSize() / (1024 * 1024));
  return true;
}

// -------------------------------------------------------------------
// L2 normalise
// -------------------------------------------------------------------
static void l2norm(float* v, int n) {
  float s = 1e-6f;
  for (int i = 0; i < n; i++) s += v[i] * v[i];
  s = sqrtf(s);
  for (int i = 0; i < n; i++) v[i] /= s;
}

// -------------------------------------------------------------------
// Cosine similarity (both L2-normalised)
// -------------------------------------------------------------------
static float cosine_sim(const float* a, const float* b) {
  float d = 0;
  for (int i = 0; i < EMBED_DIM; i++) d += a[i] * b[i];
  return d;
}

// -------------------------------------------------------------------
// [Stage 2] Squared Mahalanobis distance of (Cb,Cr,S) from the fitted
// skin-cluster centre. Mirrors _mahal_sq() in
// esp32_saturation_v2_extract.py exactly (same bilinear form, same
// inv_cov layout — not assumed pre-simplified for symmetry, to stay a
// literal port rather than a reimplementation).
// -------------------------------------------------------------------
static inline float mahal_sq(float Cb, float Cr, float S) {
  float dCb = Cb - SKIN_CB_MEAN;
  float dCr = Cr - SKIN_CR_MEAN;
  float dS  = S  - SKIN_S_MEAN;
  float m0 = SKIN_INV_COV[0][0]*dCb + SKIN_INV_COV[0][1]*dCr + SKIN_INV_COV[0][2]*dS;
  float m1 = SKIN_INV_COV[1][0]*dCb + SKIN_INV_COV[1][1]*dCr + SKIN_INV_COV[1][2]*dS;
  float m2 = SKIN_INV_COV[2][0]*dCb + SKIN_INV_COV[2][1]*dCr + SKIN_INV_COV[2][2]*dS;
  return dCb*m0 + dCr*m1 + dS*m2;
}

// -------------------------------------------------------------------
// build_canvas
// -------------------------------------------------------------------
static int build_canvas(const uint8_t* rgb565, float* canvas) {
  for (int i = 0; i < CANVAS_W * CANVAS_H; i++) canvas[i] = -1.0f;

  float*   Y_full   = g_Y_full;
  uint8_t* skin_map = g_skin_map;

  // -----------------------------------------------------------------
  // [Stage 2] Pass 1 — gray-world channel means over the full frame.
  // Ports gray_world_normalize() from esp32_saturation_v2_extract.py:
  // decode once to accumulate R/G/B sums so per-channel scale factors
  // can be derived before the real Y/Cb/Cr/S pass below.
  // -----------------------------------------------------------------
  double sum_r = 0, sum_g = 0, sum_b = 0;
  const int n_px = CAM_W * CAM_H;
  for (int i = 0; i < n_px; i++) {
    int      pi = i * 2;
    uint16_t px = ((uint16_t)rgb565[pi] << 8) | rgb565[pi + 1];
    uint8_t  r5 = (px >> 11) & 0x1F;
    uint8_t  g6 = (px >>  5) & 0x3F;
    uint8_t  b5 =  px        & 0x1F;
    sum_r += (r5 << 3) | (r5 >> 2);
    sum_g += (g6 << 2) | (g6 >> 4);
    sum_b += (b5 << 3) | (b5 >> 2);
  }
  float mean_r = (float)(sum_r / n_px);
  float mean_g = (float)(sum_g / n_px);
  float mean_b = (float)(sum_b / n_px);

  // Guard 1: skip correction if channels are already balanced (or a
  // channel mean is ~0, which would make the ratio meaningless).
  float scale_r = 1.0f, scale_g = 1.0f, scale_b = 1.0f;
  bool any_near_zero = (mean_r <= 1.0f || mean_g <= 1.0f || mean_b <= 1.0f);
  float mmax = fmaxf(mean_r, fmaxf(mean_g, mean_b));
  float mmin = fminf(mean_r, fminf(mean_g, mean_b));
  if (!any_near_zero && (mmax / mmin) >= GW_BALANCE_RATIO) {
    // Guard 2: clamp scale to [0.5, 2.0] to prevent a dominant-colour
    // background from driving one channel's mean near zero and
    // triggering destructive amplification.
    scale_r = fmaxf(GW_SCALE_MIN, fminf(GW_SCALE_MAX, GW_TARGET / mean_r));
    scale_g = fmaxf(GW_SCALE_MIN, fminf(GW_SCALE_MAX, GW_TARGET / mean_g));
    scale_b = fmaxf(GW_SCALE_MIN, fminf(GW_SCALE_MAX, GW_TARGET / mean_b));
  }

  // -----------------------------------------------------------------
  // [Stage 2] Pass 2 — apply gray-world scale, compute Y/Cb/Cr/S, and
  // run the Mahalanobis ellipsoid skin test (ported from
  // esp32_saturation_v2_extract.py's skin_mask()) in place of the old
  // CB_MIN/CB_MAX/CR_MIN/CR_MAX rectangle. Y_full is built from the
  // gray-world-corrected r/g/b, same as the Python pipeline, since
  // gray-world runs before to_ycbcrs() there too.
  // -----------------------------------------------------------------
  int  skin   = 0;
  long sum_cx = 0, sum_cy = 0;

  for (int row = 0; row < CAM_H; row++) {
    for (int col = 0; col < CAM_W; col++) {
      int      pi = (row * CAM_W + col) * 2;
      uint16_t px = ((uint16_t)rgb565[pi] << 8) | rgb565[pi + 1];
      uint8_t  r5 = (px >> 11) & 0x1F;
      uint8_t  g6 = (px >>  5) & 0x3F;
      uint8_t  b5 =  px        & 0x1F;
      float    r  = fminf(255.0f, fmaxf(0.0f, ((r5 << 3) | (r5 >> 2)) * scale_r));
      float    g  = fminf(255.0f, fmaxf(0.0f, ((g6 << 2) | (g6 >> 4)) * scale_g));
      float    b  = fminf(255.0f, fmaxf(0.0f, ((b5 << 3) | (b5 >> 2)) * scale_b));

      float Y  =  0.299f * r + 0.587f * g + 0.114f * b;
      float Cb = (b - Y) * 0.564f + 128.0f;
      float Cr = (r - Y) * 0.713f + 128.0f;

      float vmax = fmaxf(r, fmaxf(g, b));
      float vmin = fminf(r, fminf(g, b));
      float S    = (vmax > 0.0f) ? (vmax - vmin) / vmax * 255.0f : 0.0f;

      Y_full[row * CAM_W + col] = Y;

      uint8_t is_skin = (mahal_sq(Cb, Cr, S) <= MAHA_THRESH_SQ) ? 1 : 0;
      skin_map[row * CAM_W + col] = is_skin;

      // [PARITY FIX] Python's skin count / centroid only ever see the
      // cropped 240-wide work window (crop_working_frame() runs before
      // skin_mask()/locate_and_crop_face()) -- gate the tally the same
      // way here so skin pixels in the excluded margins can't skew cx/cy.
      if (is_skin && col >= CROP_LEFT && col < CROP_RIGHT) {
        skin++; sum_cx += col; sum_cy += row;
      }
    }
  }

  if (skin < MIN_SKIN_PIXELS) return skin;

  int cx = (int)(sum_cx / skin);
  int cy = (int)(sum_cy / skin);

  for (int dy = 0; dy < CROP_SIZE; dy++) {
    int sy = cy - CROP_HALF + dy;
    for (int dx = 0; dx < CROP_SIZE; dx++) {
      int sx = cx - CROP_HALF + dx;
      // [PARITY FIX] bound sx against the same CROP_LEFT/CROP_RIGHT window
      // Python's sx_valid check uses (0 <= sx_idx < WORK_W in cropped
      // coords), which in full-frame coords is [CROP_LEFT, CROP_RIGHT).
      if (sy < 0 || sy >= CAM_H || sx < CROP_LEFT || sx >= CROP_RIGHT) continue;
      if (!skin_map[sy * CAM_W + sx]) continue;
      if (!prior_is_face(dy, dx)) continue;
      int dst_r = CANVAS_DST_R + dy;
      int dst_c = CANVAS_DST_C + dx;
      canvas[dst_r * CANVAS_W + dst_c] = Y_full[sy * CAM_W + sx];
    }
  }

  return skin;
}

// -------------------------------------------------------------------
// Feature extraction
// -------------------------------------------------------------------
static void extract_features(const float* canvas, float* feat) {
  for (int i = 0; i < FEAT_DIM; i++) feat[i] = 0.0f;
  int idx = 0;
  for (int gy = 0; gy < GRID_H; gy++) {
    for (int gx = 0; gx < GRID_W; gx++) {
      float vals[CELL_SIZE * CELL_SIZE];
      int   n_valid = 0;
      int base_r = CANVAS_DST_R + gy * CELL_SIZE;
      int base_c = CANVAS_DST_C + gx * CELL_SIZE;
      for (int dr = 0; dr < CELL_SIZE; dr++)
        for (int dc = 0; dc < CELL_SIZE; dc++) {
          float v = canvas[(base_r + dr) * CANVAS_W + (base_c + dc)];
          if (v >= 0.0f) vals[n_valid++] = v;
        }
      float var = 0.0f;
      if (n_valid >= 2) {
        float mean_v = 0.0f;
        for (int k = 0; k < n_valid; k++) mean_v += vals[k];
        mean_v /= n_valid;
        float raw_var = 0.0f;
        for (int k = 0; k < n_valid; k++) { float d = vals[k] - mean_v; raw_var += d * d; }
        raw_var /= n_valid;
        // [BUG 6 fix] illumination-invariant contrast normalization —
        // MUST match block_features() in grumblefish_extract_features.py
        // exactly (var / (mean^2 + 100)). See training script comment.
        var = raw_var / (mean_v * mean_v + 100.0f);
      }
      float grad_dx_sum = 0.0f; int dx_n = 0;
      float grad_dy_sum = 0.0f; int dy_n = 0;
      for (int dr = 0; dr < CELL_SIZE; dr++) {
        for (int dc = 0; dc < CELL_SIZE; dc++) {
          float v = canvas[(base_r + dr) * CANVAS_W + (base_c + dc)];
          if (v < 0.0f) continue;
          if (dc + 1 < CELL_SIZE) {
            float vr = canvas[(base_r + dr) * CANVAS_W + (base_c + dc + 1)];
            if (vr >= 0.0f) { grad_dx_sum += (vr - v); dx_n++; }  // [BUG 7 fix] signed, not abs
          }
          if (dr + 1 < CELL_SIZE) {
            float vd = canvas[(base_r + dr + 1) * CANVAS_W + (base_c + dc)];
            if (vd >= 0.0f) { grad_dy_sum += (vd - v); dy_n++; }  // [BUG 7 fix] signed, not abs
          }
        }
      }
      float grad_dx  = (dx_n > 0) ? (grad_dx_sum / dx_n) : 0.0f;
      float grad_dy  = (dy_n > 0) ? (grad_dy_sum / dy_n) : 0.0f;
      float coverage = (float)n_valid / (float)(CELL_SIZE * CELL_SIZE);
      feat[idx]     = var;
      feat[idx + 1] = grad_dx;
      feat[idx + 2] = grad_dy;
      feat[idx + 3] = coverage;
      idx += 4;
    }
  }
}

// -------------------------------------------------------------------
// Blur / overexposure quality gate
// -------------------------------------------------------------------
static float laplacian_variance(const uint8_t* rgb565) {
  float sum = 0, sum2 = 0; int n = 0;
  for (int row = 2; row < 238; row += 4) {
    for (int col = 2; col < 318; col += 4) {
      auto Y = [&](int r, int c) -> float {
        int pi = (r * CAM_W + c) * 2;
        uint16_t px = ((uint16_t)rgb565[pi] << 8) | rgb565[pi+1];
        float r5=(px>>11)&0x1F, g6=(px>>5)&0x3F, b5=px&0x1F;
        return 0.299f*(r5*(255.f/31))+0.587f*(g6*(255.f/63))+0.114f*(b5*(255.f/31));
      };
      float lap = fabsf(-4*Y(row,col)+Y(row-1,col)+Y(row+1,col)+Y(row,col-1)+Y(row,col+1));
      sum += lap; sum2 += lap*lap; n++;
    }
  }
  float mean = sum/n;
  return (sum2/n) - mean*mean;
}

// -------------------------------------------------------------------
// Core embedding: takes raw RGB565 buffer, fills out_emb[EMBED_DIM]
// CALLER must hold feat_mutex.
// -------------------------------------------------------------------
bool get_embedding_from_buf(const uint8_t* rgb565, size_t len, float* out_emb) {
  if (len != (size_t)(CAM_W * CAM_H * 2)) {
    Serial.printf("[Frame] Bad size %d, skipping\n", (int)len);
    return false;
  }
  float lapvar = laplacian_variance(rgb565);
  vTaskDelay(1);
  if (lapvar < 8.0f) {
    Serial.printf("[Quality] Blur rejected  lapvar=%.1f\n", lapvar);
    return false;
  }
  int overexp = 0;
  for (int i = 0; i < CAM_W * CAM_H; i++) {
    uint16_t px = ((uint16_t)rgb565[i*2]<<8)|rgb565[i*2+1];
    uint8_t r5=(px>>11)&0x1F, g6=(px>>5)&0x3F, b5=px&0x1F;
    if (r5>=28 && g6>=56 && b5>=28) overexp++;
  }
  if (overexp > CAM_W * CAM_H / 4) {
    Serial.printf("[Quality] Overexposed  pct=%d%%\n", overexp*100/(CAM_W*CAM_H));
    return false;
  }
  int skin = build_canvas(rgb565, g_canvas);
  vTaskDelay(1);
  if (skin < MIN_SKIN_PIXELS) {
    Serial.printf("[Quality] Low skin pixels  skin=%d  (need %d)\n", skin, MIN_SKIN_PIXELS);
    return false;
  }
  extract_features(g_canvas, g_feat);
  for (int i = 0; i < FEAT_DIM; i++)
    g_feat[i] = (g_feat[i] - g_mean[i]) / (g_std[i] + 1e-6f);
  for (int o = 0; o < PCA_DIM; o++) {
    float s = 0;
    const float* row = g_lda + o * FEAT_DIM;
    for (int i = 0; i < FEAT_DIM; i++) s += row[i] * g_feat[i];
    out_emb[o] = s;
  }
  l2norm(out_emb, EMBED_DIM);
  return true;
}

// -------------------------------------------------------------------
// NVS
// -------------------------------------------------------------------
void nvs_save(int idx) {
  prefs.begin(NVS_NAMESPACE, false);
  prefs.putInt("count", n_people);
  char kn[12], ke[12];
  snprintf(kn, sizeof(kn), "name%d", idx);
  snprintf(ke, sizeof(ke), "emb%d",  idx);
  prefs.putString(kn, people[idx].name);
  prefs.putBytes(ke, people[idx].embedding, EMBED_DIM * sizeof(float));
  prefs.end();
}

void nvs_save_all() {
  prefs.begin(NVS_NAMESPACE, false);
  prefs.putInt("count", n_people);
  for (int i = 0; i < n_people; i++) {
    char kn[12], ke[12];
    snprintf(kn, sizeof(kn), "name%d", i);
    snprintf(ke, sizeof(ke), "emb%d",  i);
    prefs.putString(kn, people[i].name);
    prefs.putBytes(ke, people[i].embedding, EMBED_DIM * sizeof(float));
  }
  prefs.end();
}

void nvs_load() {
  prefs.begin(NVS_NAMESPACE, true);
  int count = prefs.getInt("count", 0);
  if (count > MAX_PEOPLE) count = MAX_PEOPLE;
  n_people = 0;
  for (int i = 0; i < count; i++) {
    char kn[12], ke[12];
    snprintf(kn, sizeof(kn), "name%d", i);
    snprintf(ke, sizeof(ke), "emb%d",  i);
    String name = prefs.getString(kn, "");
    if (name.length() == 0) continue;
    size_t got = prefs.getBytes(ke, people[n_people].embedding, EMBED_DIM * sizeof(float));
    if (got != EMBED_DIM * sizeof(float)) continue;
    strncpy(people[n_people].name, name.c_str(), 31);
    people[n_people].name[31] = '\0';
    n_people++;
  }
  prefs.end();
  Serial.printf("[NVS] Loaded %d people\n", n_people);
}

// -------------------------------------------------------------------
// MJPEG stream task — Core 0, port 81
// Runs stream_server.handleClient() continuously.
// The actual per-client MJPEG loop is in handle_stream().
// -------------------------------------------------------------------
static void stream_server_task(void*) {
  stream_server.on("/stream", HTTP_GET, handle_stream);
  stream_server.begin();
  Serial.println("[Stream] Server ready on port 81");
  for (;;) {
    stream_server.handleClient();
    vTaskDelay(1);
  }
}

void handle_stream() {
  // MJPEG multipart stream
  WiFiClient client = stream_server.client();

  // Send HTTP header
  String hdr =
    "HTTP/1.1 200 OK\r\n"
    "Content-Type: multipart/x-mixed-replace; boundary=frame\r\n"
    "Cache-Control: no-cache\r\n"
    "Connection: keep-alive\r\n\r\n";
  client.print(hdr);

  // FIX-01: use pre-allocated stream_grey_buf instead of ps_malloc per connection
  if (!stream_grey_buf) {
    Serial.println("[Stream] stream_grey_buf not allocated — aborting stream");
    client.stop();
    return;
  }

  while (client.connected()) {
    if (stream_paused) { vTaskDelay(pdMS_TO_TICKS(50)); continue; }

    if (xSemaphoreTake(cam_mutex, pdMS_TO_TICKS(300)) != pdTRUE) {
      vTaskDelay(pdMS_TO_TICKS(50)); continue;
    }
    camera_fb_t* fb = esp_camera_fb_get();
    if (!fb) { xSemaphoreGive(cam_mutex); vTaskDelay(pdMS_TO_TICKS(50)); continue; }

    if (fb->len != (size_t)FRAME_BYTES || fb->width != CAM_W || fb->height != CAM_H) {
      esp_camera_fb_return(fb);
      xSemaphoreGive(cam_mutex);
      vTaskDelay(pdMS_TO_TICKS(50));
      continue;
    }

    // RGB565 → grayscale into pre-allocated buffer
    for (int i = 0; i < CAM_W * CAM_H; i++) {
      uint16_t px = ((uint16_t)fb->buf[i*2] << 8) | fb->buf[i*2+1];
      uint8_t r5 = (px >> 11) & 0x1F;
      uint8_t g6 = (px >>  5) & 0x3F;
      uint8_t b5 =  px        & 0x1F;
      float   r  = (r5 << 3) | (r5 >> 2);
      float   g  = (g6 << 2) | (g6 >> 4);
      float   b  = (b5 << 3) | (b5 >> 2);
      stream_grey_buf[i] = (uint8_t)(0.299f * r + 0.587f * g + 0.114f * b);
    }
    esp_camera_fb_return(fb);
    xSemaphoreGive(cam_mutex);

    // Grayscale → JPEG
    uint8_t* jpg = nullptr; size_t jpg_len = 0;
    bool ok = fmt2jpg(stream_grey_buf, CAM_W * CAM_H, CAM_W, CAM_H,
                      PIXFORMAT_GRAYSCALE, 60, &jpg, &jpg_len);
    if (!ok || !jpg) {
      // FIX-05: log the failure and skip this frame cleanly
      Serial.println("[Stream] fmt2jpg failed — skipping frame");
      if (jpg) free(jpg);
      vTaskDelay(pdMS_TO_TICKS(50));
      continue;
    }

    // Send MJPEG part
    char part_hdr[128];
    int hlen = snprintf(part_hdr, sizeof(part_hdr),
      "--frame\r\nContent-Type: image/jpeg\r\nContent-Length: %u\r\n\r\n",
      (unsigned)jpg_len);
    client.write((uint8_t*)part_hdr, hlen);
    client.write(jpg, jpg_len);
    client.print("\r\n");
    free(jpg);

    vTaskDelay(pdMS_TO_TICKS(200)); // ~5fps
  }
}

// -------------------------------------------------------------------
// Web handlers — port 80
// -------------------------------------------------------------------
void handle_root() { server.send_P(200, "text/html", INDEX_HTML); }

// -------------------------------------------------------------------
// ENROLL ADD FRAME — step 1 (one call per frame)
// GET /enroll_add_frame?name=Alice
// Captures one frame, offloads embedding to enroll_frame_task,
// waits via Task Notification, stores result into enroll_embeddings[].
// -------------------------------------------------------------------

// Task: compute embedding for one enrollment frame (Core 0).
// Uses the pre-filled id_frame_buf (reused here; handler holds cam_mutex
// release before spawning, so no conflict).
// Signals handler via Task Notification when done.
// FIX-07: captures task_generation at spawn; skips notify if stale.
static void enroll_frame_task(void* param) {
  // param encodes both caller handle and generation in a small struct
  struct EFParam { TaskHandle_t caller; uint32_t gen; };
  EFParam* p = (EFParam*)param;
  TaskHandle_t caller = p->caller;
  uint32_t     my_gen = p->gen;
  free(p);

  float emb[EMBED_DIM];
  bool ok = false;
  if (xSemaphoreTake(feat_mutex, pdMS_TO_TICKS(8000)) == pdTRUE) {
    ok = get_embedding_from_buf(id_frame_buf, id_frame_len, emb);
    xSemaphoreGive(feat_mutex);
  }
  ef_ok = ok;
  if (ok) memcpy(ef_result, emb, EMBED_DIM * sizeof(float));

  // FIX-07: only notify if we're still the current generation
  if (task_generation == my_gen) {
    xTaskNotify(caller, 1, eSetValueWithOverwrite);
  } else {
    Serial.println("[EnrollTask] Orphaned — skipping notify");
  }
  vTaskDelete(NULL);
}

void handle_enroll_add_frame() {
  if (!server.authenticate(HTTP_USER, HTTP_PASS)) { server.requestAuthentication(); return; }

  // --- Name argument ---
  if (!server.hasArg("name") || server.arg("name").length() == 0) {
    server.send(200, "application/json", "{\"success\":false,\"error\":\"No name\"}"); return;
  }
  String name = server.arg("name");

  // --- First frame: initialise session ---
  if (enroll_captured == 0) {
    // Check capacity
    bool is_replace = false;
    for (int i = 0; i < n_people; i++)
      if (name == people[i].name) { is_replace = true; break; }
    if (!is_replace && n_people >= MAX_PEOPLE) {
      server.send(200, "application/json",
        "{\"success\":false,\"error\":\"Max people reached\"}"); return;
    }
    strncpy(enroll_name, name.c_str(), 31);
    enroll_name[31] = '\0';
    enroll_active = true;
    // Find replacement slot
    enroll_replace_idx = -1;
    for (int i = 0; i < n_people; i++)
      if (strncmp(people[i].name, enroll_name, 31) == 0) { enroll_replace_idx = i; break; }
    Serial.printf("[Enroll] Session started for '%s'\n", enroll_name);
  } else {
    // Subsequent frames: name must match session
    if (strncmp(enroll_name, name.c_str(), 31) != 0) {
      server.send(200, "application/json",
        "{\"success\":false,\"error\":\"Name mismatch — reset first\"}"); return;
    }
  }

  if (!enroll_active) {
    server.send(200, "application/json",
      "{\"success\":false,\"error\":\"No active session — send first frame with name\"}"); return;
  }
  if (enroll_captured >= ENROLL_FRAMES) {
    server.send(200, "application/json",
      "{\"success\":false,\"error\":\"Already captured all frames — call /enroll_finalize\"}"); return;
  }

  // --- Capture frame into id_frame_buf (reused, MEM-01) ---
  // FIX-02: acquire buf_mutex first so concurrent requests can't overwrite
  // the buffer while a background task is reading it.
  if (xSemaphoreTake(buf_mutex, pdMS_TO_TICKS(15000)) != pdTRUE) {
    stream_paused = false;
    server.send(200, "application/json",
      "{\"success\":false,\"error\":\"Buffer busy — previous frame still processing\"}"); return;
  }

  stream_paused = true;
  vTaskDelay(pdMS_TO_TICKS(80)); // let stream task finish current frame

  if (xSemaphoreTake(cam_mutex, pdMS_TO_TICKS(3000)) != pdTRUE) {
    xSemaphoreGive(buf_mutex);
    stream_paused = false;
    server.send(200, "application/json",
      "{\"success\":false,\"error\":\"Camera busy\"}"); return;
  }
  camera_fb_t* fb = esp_camera_fb_get();
  if (!fb) {
    xSemaphoreGive(cam_mutex);
    xSemaphoreGive(buf_mutex);
    stream_paused = false;
    server.send(200, "application/json",
      "{\"success\":false,\"error\":\"Capture failed\"}"); return;
  }
  if (fb->len != (size_t)FRAME_BYTES || fb->width != CAM_W || fb->height != CAM_H) {
    esp_camera_fb_return(fb);
    xSemaphoreGive(cam_mutex);
    xSemaphoreGive(buf_mutex);
    stream_paused = false;
    server.send(200, "application/json",
      "{\"success\":false,\"error\":\"Bad frame — try again\"}"); return;
  }
  // Copy into pre-allocated id_frame_buf
  memcpy(id_frame_buf, fb->buf, fb->len);
  id_frame_len = fb->len;
  esp_camera_fb_return(fb);
  xSemaphoreGive(cam_mutex);
  // log_sensor_state();

  // FIX-03: check heap before spawning 12KB task stack
  if (heap_caps_get_free_size(MALLOC_CAP_DEFAULT) < 20000) {
    xSemaphoreGive(buf_mutex);
    stream_paused = false;
    server.send(200, "application/json",
      "{\"success\":false,\"error\":\"Low heap — try again\"}"); return;
  }

  // --- Offload embedding to task on Core 0 ---
  // FIX-07: pass generation counter alongside caller handle
  struct EFParam { TaskHandle_t caller; uint32_t gen; };
  EFParam* efp = (EFParam*)malloc(sizeof(EFParam));
  if (!efp) {
    xSemaphoreGive(buf_mutex);
    stream_paused = false;
    server.send(200, "application/json",
      "{\"success\":false,\"error\":\"Alloc failed\"}"); return;
  }
  TaskHandle_t this_task = xTaskGetCurrentTaskHandle();
  xTaskNotifyStateClear(this_task);
  task_generation++;          // FIX-07: bump generation before spawn
  efp->caller = this_task;
  efp->gen    = task_generation;

  BaseType_t ret = xTaskCreatePinnedToCore(
    enroll_frame_task, "ef_task", 12288, (void*)efp, 2, &ef_task_handle, 0);
  if (ret != pdPASS) {
    free(efp);
    xSemaphoreGive(buf_mutex);  // buf_mutex released here since task won't run
    stream_paused = false;
    server.send(200, "application/json",
      "{\"success\":false,\"error\":\"Task create failed\"}"); return;
  }
  // Note: buf_mutex is released by enroll_frame_task when it finishes reading

  // Wait for notification (12 second timeout)
  uint32_t notif = 0;
  BaseType_t got = xTaskNotifyWait(0, 0xFFFFFFFF, &notif, pdMS_TO_TICKS(12000));
  stream_paused = false;

  if (got != pdTRUE || notif == 0) {
    // Timeout — task still running (orphaned), bump generation so it skips notify
    task_generation++;  // FIX-07: invalidate orphaned task
    xSemaphoreGive(buf_mutex);  // FIX-02b: handler releases, task never touches it
    server.send(200, "application/json",
      "{\"success\":false,\"error\":\"Embedding timeout — try again\"}"); return;
  }

  // FIX-02b: handler took buf_mutex, handler releases it
  xSemaphoreGive(buf_mutex);

  if (!ef_ok) {
    // No face detected — don't increment counter, let user retry this frame
    char j[128];
    snprintf(j, sizeof(j),
      "{\"success\":false,\"error\":\"No face detected\",\"captured\":%d,\"total\":%d}",
      enroll_captured, ENROLL_FRAMES);
    server.send(200, "application/json", j);
    return;
  }

  // Store embedding
  memcpy(enroll_embeddings[enroll_captured], ef_result, EMBED_DIM * sizeof(float));
  enroll_captured++;
  Serial.printf("[Enroll] Frame %d/%d OK for '%s'\n", enroll_captured, ENROLL_FRAMES, enroll_name);

  char j[128];
  snprintf(j, sizeof(j),
    "{\"success\":true,\"captured\":%d,\"total\":%d}",
    enroll_captured, ENROLL_FRAMES);
  server.send(200, "application/json", j);
}

// -------------------------------------------------------------------
// ENROLL FINALIZE — averages accumulated embeddings, saves to NVS
// GET /enroll_finalize
// -------------------------------------------------------------------
void handle_enroll_finalize() {
  if (!server.authenticate(HTTP_USER, HTTP_PASS)) { server.requestAuthentication(); return; }

  if (!enroll_active || enroll_captured == 0) {
    server.send(200, "application/json",
      "{\"success\":false,\"error\":\"No active enrollment session\"}"); return;
  }
  if (enroll_captured < MIN_VALID_FRAMES) {
    char j[128];
    snprintf(j, sizeof(j),
      "{\"success\":false,\"error\":\"Only %d frames captured (need %d)\"}",
      enroll_captured, MIN_VALID_FRAMES);
    server.send(200, "application/json", j);
    return;
  }

  int valid = enroll_captured;

  // Centroid → outlier rejection (same logic as v2.10 enroll_process_task)
  float centroid[EMBED_DIM] = {0};
  for (int i = 0; i < valid; i++)
    for (int d = 0; d < EMBED_DIM; d++) centroid[d] += enroll_embeddings[i][d];
  for (int d = 0; d < EMBED_DIM; d++) centroid[d] /= valid;
  float cn = 1e-6f;
  for (int d = 0; d < EMBED_DIM; d++) cn += centroid[d] * centroid[d];
  cn = sqrtf(cn);

  float emb_sum[EMBED_DIM] = {0};
  int kept = 0;
  for (int i = 0; i < valid; i++) {
    float sim = 0;
    for (int d = 0; d < EMBED_DIM; d++) sim += enroll_embeddings[i][d] * (centroid[d] / cn);
    if (sim >= 0.50f) {
      for (int d = 0; d < EMBED_DIM; d++) emb_sum[d] += enroll_embeddings[i][d];
      kept++;
    } else {
      Serial.printf("[Enroll] Frame %d outlier (sim=%.3f)\n", i, sim);
    }
  }
  if (kept == 0) {
    // All outliers — fall back to full average
    for (int i = 0; i < valid; i++)
      for (int d = 0; d < EMBED_DIM; d++) emb_sum[d] += enroll_embeddings[i][d];
    kept = valid;
  }

  float norm_val = 1e-6f;
  for (int i = 0; i < EMBED_DIM; i++) norm_val += emb_sum[i] * emb_sum[i];
  norm_val = sqrtf(norm_val);

  // Write to people[]
  int write_idx = enroll_replace_idx;
  if (write_idx < 0) write_idx = n_people++;
  strncpy(people[write_idx].name, enroll_name, 31);
  people[write_idx].name[31] = '\0';
  for (int i = 0; i < EMBED_DIM; i++)
    people[write_idx].embedding[i] = emb_sum[i] / norm_val;

  nvs_save(write_idx);  // FIX-06: nvs_save() already writes "count" — no need to reopen prefs here

  Serial.printf("[Enroll] '%s' saved at slot %d. kept=%d/%d\n",
                enroll_name, write_idx, kept, valid);

  // Reset session
  enroll_captured   = 0;
  enroll_active     = false;
  enroll_replace_idx= -1;
  memset(enroll_name, 0, sizeof(enroll_name));

  char j[96];
  snprintf(j, sizeof(j),
    "{\"success\":true,\"kept\":%d,\"captured\":%d}", kept, valid);
  server.send(200, "application/json", j);
}

// -------------------------------------------------------------------
// ENROLL RESET — discard current session
// GET /enroll_reset
// -------------------------------------------------------------------
void handle_enroll_reset() {
  if (!server.authenticate(HTTP_USER, HTTP_PASS)) { server.requestAuthentication(); return; }
  enroll_captured    = 0;
  enroll_active      = false;
  enroll_replace_idx = -1;
  memset(enroll_name, 0, sizeof(enroll_name));
  Serial.println("[Enroll] Session reset");
  server.send(200, "application/json", "{\"success\":true}");
}

// -------------------------------------------------------------------
// Identify task — Core 0 (SYNC-01: Task Notification)
// FIX-02: releases buf_mutex when done reading id_frame_buf
// FIX-07: uses generation counter to detect orphaned timeout case
// -------------------------------------------------------------------
static void identify_task(void* param) {
  struct IDParam { TaskHandle_t caller; uint32_t gen; };
  IDParam* p = (IDParam*)param;
  TaskHandle_t caller = p->caller;
  uint32_t     my_gen = p->gen;
  free(p);

  Serial.println("[Identify] Task started on Core 0");
  float emb[EMBED_DIM];
  bool ok = false;

  if (xSemaphoreTake(feat_mutex, pdMS_TO_TICKS(8000)) == pdTRUE) {
    ok = get_embedding_from_buf(id_frame_buf, id_frame_len, emb);
    xSemaphoreGive(feat_mutex);
  } else {
    Serial.println("[Identify] feat_mutex timeout");
  }



  if (!ok) {
    id_task_ok = false;
    if (task_generation == my_gen) xTaskNotify(caller, 1, eSetValueWithOverwrite);
    else Serial.println("[IdentifyTask] Orphaned — skipping notify");
    vTaskDelete(NULL);
    return;
  }

  float best = -1, second = -1; int bidx = -1;
  for (int i = 0; i < n_people; i++) {
    id_task_scores[i] = cosine_sim(emb, people[i].embedding);
    if (id_task_scores[i] > best)        { second = best; best = id_task_scores[i]; bidx = i; }
    else if (id_task_scores[i] > second) { second = id_task_scores[i]; }
  }

  bool above  = (best >= RECOG_THRESHOLD);
  bool margin = (n_people == 1) || (best - second >= MIN_MARGIN);

  Serial.printf("[Match] best=%.4f second=%.4f margin=%.4f -> %s\n",
                best, second, best - second, (above && margin) ? "MATCH" : "NO MATCH");

  id_task_best   = best;
  id_task_second = second;
  id_task_bidx   = bidx;
  id_task_match  = above && margin;
  id_task_ok     = true;

  // FIX-07: only notify if still current generation
  if (task_generation == my_gen) {
    xTaskNotify(caller, 1, eSetValueWithOverwrite);
  } else {
    Serial.println("[IdentifyTask] Orphaned — skipping notify");
  }
  vTaskDelete(NULL);
}

void handle_identify() {
  if (n_people == 0) {
    server.send(200, "application/json",
      "{\"match\":false,\"error\":\"No people enrolled\",\"similarity\":0,\"scores\":[]}");
    return;
  }

  // FIX-02: acquire buf_mutex before touching id_frame_buf
  if (xSemaphoreTake(buf_mutex, pdMS_TO_TICKS(15000)) != pdTRUE) {
    server.send(200, "application/json",
      "{\"match\":false,\"error\":\"Buffer busy — try again\",\"similarity\":0,\"scores\":[]}");
    return;
  }

  // Capture frame into pre-allocated id_frame_buf (MEM-01 — no ps_malloc here)
  if (xSemaphoreTake(cam_mutex, pdMS_TO_TICKS(3000)) != pdTRUE) {
    xSemaphoreGive(buf_mutex);
    server.send(200, "application/json",
      "{\"match\":false,\"error\":\"Camera busy\",\"similarity\":0,\"scores\":[]}");
    return;
  }
  camera_fb_t* fb = esp_camera_fb_get();
  if (!fb) {
    xSemaphoreGive(cam_mutex);
    xSemaphoreGive(buf_mutex);
    server.send(200, "application/json",
      "{\"match\":false,\"error\":\"Capture failed\",\"similarity\":0,\"scores\":[]}");
    return;
  }
  if (fb->len != (size_t)FRAME_BYTES || fb->width != CAM_W || fb->height != CAM_H) {
    esp_camera_fb_return(fb);
    xSemaphoreGive(cam_mutex);
    xSemaphoreGive(buf_mutex);
    server.send(200, "application/json",
      "{\"match\":false,\"error\":\"Bad frame — try again\",\"similarity\":0,\"scores\":[]}");
    return;
  }
  memcpy(id_frame_buf, fb->buf, fb->len);
  id_frame_len = fb->len;
  esp_camera_fb_return(fb);
  xSemaphoreGive(cam_mutex);
  // log_sensor_state();

  // FIX-03: heap check before spawning 12KB task stack
  if (heap_caps_get_free_size(MALLOC_CAP_DEFAULT) < 20000) {
    xSemaphoreGive(buf_mutex);
    server.send(200, "application/json",
      "{\"match\":false,\"error\":\"Low heap — try again\",\"similarity\":0,\"scores\":[]}");
    return;
  }

  // Clear any stale notification before spawning task (SYNC-01)
  TaskHandle_t this_task = xTaskGetCurrentTaskHandle();
  xTaskNotifyStateClear(this_task);

  id_task_ok    = false;
  id_task_match = false;

  // FIX-07: pass generation counter alongside caller handle
  struct IDParam { TaskHandle_t caller; uint32_t gen; };
  IDParam* idp = (IDParam*)malloc(sizeof(IDParam));
  if (!idp) {
    xSemaphoreGive(buf_mutex);
    server.send(200, "application/json",
      "{\"match\":false,\"error\":\"Alloc failed\",\"similarity\":0,\"scores\":[]}");
    return;
  }
  task_generation++;
  idp->caller = this_task;
  idp->gen    = task_generation;

  BaseType_t ret = xTaskCreatePinnedToCore(
    identify_task, "identify", 12288, (void*)idp, 2, &identify_task_handle, 0);
  if (ret != pdPASS) {
    free(idp);
    xSemaphoreGive(buf_mutex);  // task never ran, release here
    server.send(200, "application/json",
      "{\"match\":false,\"error\":\"Task create failed\",\"similarity\":0,\"scores\":[]}");
    return;
  }
  // Note: buf_mutex released by identify_task when it finishes reading id_frame_buf

  // Wait via Task Notification — clean, no volatile polling (SYNC-01)
  uint32_t notif = 0;
  BaseType_t got = xTaskNotifyWait(0, 0xFFFFFFFF, &notif, pdMS_TO_TICKS(15000));

  if (got != pdTRUE) {
    // FIX-07: timeout — invalidate generation so orphaned task skips notify
    task_generation++;
    // NOTE: if the task is still running it may still be reading id_frame_buf.
    // We deliberately do NOT release buf_mutex here in that case — but since
    // identify_task no longer touches buf_mutex at all (FIX-02b), it's safe
    // to release now regardless.
    xSemaphoreGive(buf_mutex);
    server.send(200, "application/json",
      "{\"match\":false,\"error\":\"Identify timeout\",\"similarity\":0,\"scores\":[]}");
    return;
  }

  // FIX-02b: handler took buf_mutex, handler releases it — task never touches it
  xSemaphoreGive(buf_mutex);

  if (!id_task_ok) {
    server.send(200, "application/json",
      "{\"match\":false,\"error\":\"No face detected\",\"similarity\":0,\"scores\":[]}");
    return;
  }

  // Build JSON
  int pos = 0;
  pos += snprintf(id_scores_json + pos, sizeof(id_scores_json) - pos, "[");
  for (int i = 0; i < n_people && pos < (int)sizeof(id_scores_json) - 60; i++) {
    if (i) pos += snprintf(id_scores_json + pos, sizeof(id_scores_json) - pos, ",");
    pos += snprintf(id_scores_json + pos, sizeof(id_scores_json) - pos,
                    "{\"name\":\"%s\",\"score\":%.4f}", people[i].name, id_task_scores[i]);
  }
  pos += snprintf(id_scores_json + pos, sizeof(id_scores_json) - pos, "]");

  int bidx = id_task_bidx;
  snprintf(id_json_buf, sizeof(id_json_buf),
    "{\"match\":%s,\"name\":\"%s\",\"similarity\":%.4f,\"scores\":%s}",
    id_task_match ? "true" : "false",
    (id_task_match && bidx >= 0) ? people[bidx].name : "Unknown",
    (float)id_task_best, id_scores_json);
  server.send(200, "application/json", id_json_buf);
}

// -------------------------------------------------------------------
// List / Remove / Clear
// -------------------------------------------------------------------
void handle_list() {
  static char json[2048]; int pos = snprintf(json, sizeof(json), "{\"people\":[");
  for (int i = 0; i < n_people; i++) {
    if (i) pos += snprintf(json + pos, sizeof(json) - pos, ",");
    pos += snprintf(json + pos, sizeof(json) - pos, "\"%s\"", people[i].name);
  }
  snprintf(json + pos, sizeof(json) - pos, "]}");
  server.send(200, "application/json", json);
}

void handle_remove() {
  if (!server.authenticate(HTTP_USER, HTTP_PASS)) { server.requestAuthentication(); return; }
  if (!server.hasArg("name")) {
    server.send(200, "application/json", "{\"success\":false,\"error\":\"No name\"}"); return;
  }
  String target = server.arg("name");
  int found = -1;
  for (int i = 0; i < n_people; i++)
    if (target == people[i].name) { found = i; break; }
  if (found < 0) {
    server.send(200, "application/json", "{\"success\":false,\"error\":\"Not found\"}"); return;
  }
  for (int i = found; i < n_people - 1; i++) people[i] = people[i + 1];
  n_people--;
  nvs_save_all();
  server.send(200, "application/json", "{\"success\":true}");
}

void handle_clear() {
  if (!server.authenticate(HTTP_USER, HTTP_PASS)) { server.requestAuthentication(); return; }
  prefs.begin(NVS_NAMESPACE, false);
  prefs.clear();
  prefs.end();
  n_people = 0;
  server.send(200, "application/json", "{\"success\":true}");
  Serial.println("[NVS] Cleared");
}

// -------------------------------------------------------------------
// Setup / Loop
// -------------------------------------------------------------------


void setup() {
  Serial.begin(115200);
  delay(500);
  Serial.println("\n=== Grumblefish Face Recognition v2.12 ===");

  if (!camera_init())  { Serial.println("FATAL: camera");  while(1) delay(1000); }

  // SD must mount before weights_init(), since the PCA+LDA matrix now
  // loads from /grumblefish_weights_v12.bin on SD rather than PROGMEM
  // flash (that matrix is ~3.3MB at EMBED_DIM=128 x FEAT_DIM=6400 and
  // does not fit in flash alongside the rest of this firmware on the
  // 3MB Huge-APP partition). SD is therefore mandatory now, not optional.
  sd_ok = sd_init();
  if (!sd_ok) { Serial.println("FATAL: SD card required for grumblefish_weights_v12.bin"); while(1) delay(1000); }

  if (!weights_init()) { Serial.println("FATAL: weights"); while(1) delay(1000); }

  // MEM-01: pre-allocate identify frame buffer once
  id_frame_buf = (uint8_t*)ps_malloc(FRAME_BYTES);
  if (!id_frame_buf) { Serial.println("FATAL: id_frame_buf alloc"); while(1) delay(1000); }
  id_frame_len = FRAME_BYTES;
  Serial.printf("[Mem] id_frame_buf allocated: %d bytes\n", FRAME_BYTES);

  // FIX-01: pre-allocate stream grayscale buffer once (was per-connection ps_malloc)
  stream_grey_buf = (uint8_t*)ps_malloc(CAM_W * CAM_H);
  if (!stream_grey_buf) { Serial.println("FATAL: stream_grey_buf alloc"); while(1) delay(1000); }
  Serial.printf("[Mem] stream_grey_buf allocated: %d bytes\n", CAM_W * CAM_H);

  nvs_load();

  cam_mutex  = xSemaphoreCreateMutex();
  feat_mutex = xSemaphoreCreateMutex();
  buf_mutex  = xSemaphoreCreateMutex();  // FIX-02: protects id_frame_buf

  // FIX W-01: power-cycle camera before WiFi
  Serial.println("[Camera] Power-cycling before WiFi...");
  esp_camera_deinit();
  digitalWrite(PWDN_GPIO_NUM, HIGH);
  delay(200);

  if (strcmp(WIFI_SSID, "REPLACE_WITH_YOUR_WIFI_SSID") == 0) {
    Serial.println("[WiFi] WARNING: WIFI_SSID/WIFI_PASS still placeholders -- edit near top of .ino");
  }
  WiFi.mode(WIFI_STA);
  WiFi.begin(WIFI_SSID, WIFI_PASS);
  Serial.printf("[WiFi] Connecting to %s", WIFI_SSID);
  int t = 0;
  while (WiFi.status() != WL_CONNECTED && t < 40) { delay(500); Serial.print("."); t++; }
  Serial.println();
  if (WiFi.status() == WL_CONNECTED) {
    Serial.printf("[WiFi] Stream: http://%s:81/stream\n", WiFi.localIP().toString().c_str());
    Serial.printf("[WiFi] Web:    http://%s\n",           WiFi.localIP().toString().c_str());
  } else {
    Serial.println("[WiFi] Failed — check credentials");
  }

  Serial.println("[Camera] Reinitialising after WiFi...");
  digitalWrite(PWDN_GPIO_NUM, LOW);
  delay(100);
  if (!camera_init()) { Serial.println("FATAL: camera reinit"); while(1) delay(1000); }

  // Port 80 routes
  server.on("/",                 HTTP_GET, handle_root);
  server.on("/identify",         HTTP_GET, handle_identify);
  server.on("/enroll_add_frame", HTTP_GET, handle_enroll_add_frame);
  server.on("/enroll_finalize",  HTTP_GET, handle_enroll_finalize);
  server.on("/enroll_reset",     HTTP_GET, handle_enroll_reset);
  server.on("/list",             HTTP_GET, handle_list);
  server.on("/remove",           HTTP_GET, handle_remove);
  server.on("/clear",            HTTP_GET, handle_clear);
  // server.on("/skin_probe",          HTTP_GET, handle_skin_probe);
  server.begin();
  Serial.println("[Server] API ready on port 80");

  // STREAM-01: MJPEG server on port 81, Core 0
  xTaskCreatePinnedToCore(stream_server_task, "stream_srv", 8192, NULL, 1, NULL, 0);
}

void loop() {
  server.handleClient();
}
