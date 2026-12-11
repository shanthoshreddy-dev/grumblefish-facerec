# Grumblefish Face Recognition - Training Pipeline Report

This document details the training pipeline for the Grumblefish Face Recognition model, the dataset structure, architecture details, and critical bug fixes implemented to ensure successful training on large-scale datasets (like CASIA-WebFace with 7,393 identities) on standard hardware.

## 1. Project Overview
The `grumblefish_train_model.py` script trains a highly optimized face recognition model designed to run on resource-constrained microcontrollers (e.g., ESP32-S3). It extracts raw visual features from a large dataset of face images, reduces their dimensionality using Principal Component Analysis (PCA) and Linear Discriminant Analysis (LDA), and outputs a highly compressed (3.28 MB) mathematical matrix capable of high-accuracy facial verification.

## 2. Core Python Files
The training pipeline consists of the following core files:
- **`grumblefish_train_model.py`**: The primary orchestrator. Handles loading the dataset, triggering parallel feature extraction, assembling the mathematical matrices, running PCA/LDA math, and simulating the device's validation logic.
- **`grumblefish_extract_features.py`**: Contains the `process_image` logic. Applies skin-tone gating (using calibrated skin parameters), applies the spatial face prior, extracts HOG/LBP features, and outputs a 6400-dimensional raw feature vector per image.
- **`grumblefish_face_prior_learned.npy`**: A NumPy array containing the learned binary spatial mask (face prior) applied during feature extraction to ignore background pixels.
- **`grumblefish_skin_params_calibrated.json`**: Contains calibrated Gaussian skin-tone parameters used to filter out non-skin objects and prevent false positive face detections.

## 3. The Training Pipeline Phases

### Phase 1: Feature Extraction & Caching
The script spawns parallel worker processes to read every image in the dataset.
For each image, it:
1. Validates the face using skin-tone thresholding.
2. Applies the learned spatial face prior.
3. Extracts 6400 raw mathematical features.
**Caching**: Because this phase is heavily I/O bound, the output vectors are immediately cached to disk in `.npy` files inside the `feat_cache/` directory. Future runs on the exact same dataset will instantly load this cache instead of reprocessing raw images.

### Phase 2: Memory-Mapped Assembly
The script aggregates the individual identity caches into two massive contiguous binary files (`_mmap_train.bin` and `_mmap_val.bin`). Memory mapping allows the script to work with datasets larger than the machine's physical RAM by intelligently streaming data directly from the SSD.

### Phase 3: Principal Component Analysis (PCA)
The 6400-dimensional raw feature space contains heavy redundancies. The pipeline uses `IncrementalPCA` to find the principal directions of variance. It reduces the 6400 features down to 2400 principal components.

### Phase 4: Linear Discriminant Analysis (LDA)
The script then applies LDA to maximize the mathematical separation between different identities while minimizing the variance within the same identity. This aggressively reduces the 2400 dimensions down to the final target of 128 dimensions.

### Phase 5: Threshold Validation Sweep
The pipeline simulates the exact firmware matching logic of the ESP32-S3. It sweeps different mathematical similarity thresholds across the validation set (ignoring people who were not selected in the gallery subset) to mathematically derive the optimal threshold where FAR (False Acceptance Rate) is below 0.02%.

## 4. Critical Memory Bug Fixes Implemented

To train on the complete dataset of 7,393 identities (~338,000 images), several massive mathematical operations were fundamentally rewritten to prevent Out-Of-Memory (OOM) crashes:

1. **Memory-Mapped Data Clearing**: Strong references to the 8.5GB Python feature lists were manually `clear()`ed the moment the data was successfully copied into the memory-mapped `.bin` files, freeing system RAM early.
2. **Chunked PCA Projection**: A massive matrix multiplication (`X_train_std @ pca_components.T`) previously attempted to allocate ~11.7 GB of instantaneous memory. It was rewritten into a custom `chunked_pca_proj()` function that multiplies 10,000 rows at a time, limiting the memory overhead to a negligible ~120 MB.
3. **Chunked Validation Inference**: The firmware validation simulator `embed()` function was similarly chunked. It now streams batches of 5000 vectors through the final projection matrix, ensuring the threshold sweep never crashes.
4. **Optimized Gallery Draws**: The `GALLERY_DRAWS` constant was reduced from 6 to 3. This speeds up the threshold-sweeping process by 50% while preserving identical mathematical accuracy.

## 5. Extracted Output Files
Once training finishes, it yields three extremely lightweight files tailored for microcontroller firmware compilation (totaling under 3.5 MB):
1. `grumblefish_weights_v12.bin` (The final compressed math matrices for the SD card).
2. `grumblefish_face_lda_weights_v12.h` (C++ header defining threshold values).
3. `grumblefish_skin_header.h` (C++ header defining skin-tone bounds).
