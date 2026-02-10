# Audio-to-Face Generation Project Architecture

## 1. High-Level System Overview

```
┌─────────────────────────────────────────────────────────────────────────┐
│                   AUDIO-TO-FACE GENERATION SYSTEM                       │
├─────────────────────────────────────────────────────────────────────────┤
│                                                                          │
│  INPUT: Audio Waveform (16kHz, mono)                                    │
│     ↓                                                                    │
│  [Audio Preprocessing & Augmentation]                                   │
│     ↓                                                                    │
│  [SEGAN Audio Encoder] → 128-dim Audio Embedding                        │
│     ↓                                                                    │
│  [Image Generator Network] → Generated Face Image (64×64 or 128×128)    │
│     ↓                                                                    │
│  [Image Discriminator] ← Real Images (for adversarial loss)             │
│     ↓                                                                    │
│  OUTPUT: Generated face image, Loss values                              │
│                                                                          │
└─────────────────────────────────────────────────────────────────────────┘
```

---

## 2. Detailed Model Architecture

```
┌────────────────────────────────────────────────────────────────────────────────────┐
│                            GENERATOR (models/generator.py)                         │
├────────────────────────────────────────────────────────────────────────────────────┤
│                                                                                    │
│  ┌─ Audio Input (16kHz, 16384 samples = 1 second)                                │
│  │  Shape: [B, 1, 16384]                                                          │
│  │    ↓                                                                            │
│  ├─ [SEGAN Discriminator - Audio Encoder]                                        │
│  │  - DiscBlock(1, d_fmaps[0], kwidth=31)  → [B, 64, 4096]                      │
│  │  - DiscBlock(64, d_fmaps[1], kwidth=31) → [B, 128, 1024]                     │
│  │  - DiscBlock(128, d_fmaps[2], kwidth=31) → [B, 256, 256]                     │
│  │  - DiscBlock(256, d_fmaps[3], kwidth=31) → [B, 512, 64]                      │
│  │  - FC Layer (3072 → 256 → 128 → 128)     → [B, 128]                          │
│  │    ↓                                                                            │
│  ├─ 128-dim Audio Embedding                                                       │
│  │    ↓                                                                            │
│  ├─ [Auxiliary Classifier]                                                        │
│  │  - Maps embedding → 10-class speaker logits (softmax loss)                    │
│  │    ↓                                                                            │
│  ├─ [Image Generator (netG)]                                                      │
│  │  - Transposed Convolution Stack                                                │
│  │  - Takes 128-dim embedding as input                                            │
│  │  - Skip connections from encoder                                               │
│  │  - Upsamples to 64×64 or 128×128 face image                                   │
│  │    ↓                                                                            │
│  └─ Generated Face Image: [B, 3, 64, 64] or [B, 3, 128, 128]                    │
│                                                                                    │
└────────────────────────────────────────────────────────────────────────────────────┘

┌────────────────────────────────────────────────────────────────────────────────────┐
│                        DISCRIMINATOR (models/new_discriminator.py)                 │
├────────────────────────────────────────────────────────────────────────────────────┤
│                                                                                    │
│  INPUT 1: Face Image (Real or Generated)                                          │
│    ├─ Shape: [B, 3, 64, 64]                                                      │
│    │    ↓                                                                          │
│    └─ [Conv2D Feature Extraction Layers]                                          │
│         ↓                                                                          │
│  INPUT 2: Audio Embedding (from SEGAN Discriminator)                              │
│    ├─ Shape: [B, 128]                                                             │
│    │    ↓                                                                          │
│    └─ [Spatially Replicate & Concatenate]                                         │
│         ↓                                                                          │
│  INPUT 3: Mouth Landmarks (from MediaPipe)                                        │
│    ├─ Shape: [B, 80] (40 landmarks × 2 coordinates)                               │
│    │    ↓                                                                          │
│    └─ [Replicate & Concatenate]                                                   │
│         ↓                                                                          │
│  [Concatenated Feature Maps]                                                      │
│    ↓                                                                              │
│  [Additional Conv Layers]                                                         │
│    ↓                                                                              │
│  [Real/Fake Classification] → Output: [B, 1] (probability)                       │
│                                                                                    │
└────────────────────────────────────────────────────────────────────────────────────┘
```

---

## 3. Training Pipeline (One Epoch)

```
┌─────────────────────────────────────────────────────────────────────────────────────┐
│                            TRAINING LOOP (trainer.py)                              │
├─────────────────────────────────────────────────────────────────────────────────────┤
│                                                                                     │
│  For each batch in dataset:                                                        │
│  ┌────────────────────────────────────────────────────────────────────────────┐   │
│  │ STEP 1: Load Batch Data                                                    │   │
│  ├────────────────────────────────────────────────────────────────────────────┤   │
│  │  - real_face: [B, 3, 64, 64]                                               │   │
│  │  - wrong_face: [B, 3, 64, 64] (mismatched audio)                           │   │
│  │  - audio: [B, 1, 16384]                                                    │   │
│  │  - onehot: [B, 10] (speaker ID)                                            │   │
│  └────────────────────────────────────────────────────────────────────────────┘   │
│                                                                                     │
│  ┌────────────────────────────────────────────────────────────────────────────┐   │
│  │ STEP 2: Discriminator (D) Forward Pass                                     │   │
│  ├────────────────────────────────────────────────────────────────────────────┤   │
│  │  2a. Extract Audio Embedding                                               │   │
│  │      audio_emb = segan_discriminator(audio)  # [B, 128]                    │   │
│  │                                                                              │   │
│  │  2b. Extract Landmarks (MediaPipe)                                         │   │
│  │      real_lmarks = extract_lip_landmarks(real_face)   # [B, 80]           │   │
│  │      wrong_lmarks = extract_lip_landmarks(wrong_face) # [B, 80]           │   │
│  │      (DONE EVERY BATCH for D-step)                                         │   │
│  │                                                                              │   │
│  │  2c. Pass through Discriminator                                             │   │
│  │      d_real = D(real_face, audio_emb, real_lmarks)    # [B, 1]            │   │
│  │      d_wrong = D(wrong_face, audio_emb, wrong_lmarks) # [B, 1]            │   │
│  │                                                                              │   │
│  │  2d. Generate Fake Image                                                   │   │
│  │      fake_face = G(audio)                             # [B, 3, 64, 64]    │   │
│  │      fake_lmarks = extract_lip_landmarks(fake_face)   # [B, 80]           │   │
│  │      d_fake = D(fake_face, audio_emb, fake_lmarks)    # [B, 1]            │   │
│  └────────────────────────────────────────────────────────────────────────────┘   │
│                                                                                     │
│  ┌────────────────────────────────────────────────────────────────────────────┐   │
│  │ STEP 3: Discriminator Loss Computation                                     │   │
│  ├────────────────────────────────────────────────────────────────────────────┤   │
│  │  loss_d = MSE(d_real, 1) + MSE(d_fake, 0) + MSE(d_wrong, 0)                │   │
│  │                                                                              │   │
│  │  Every 10 epochs (conditional):                                             │   │
│  │    sync_loss = MSE(real_lmarks, computed_lmarks_from_audio)                │   │
│  │    loss_d += land_coef * sync_loss                                          │   │
│  └────────────────────────────────────────────────────────────────────────────┘   │
│                                                                                     │
│  ┌────────────────────────────────────────────────────────────────────────────┐   │
│  │ STEP 4: Update Discriminator (Backward Pass)                               │   │
│  ├────────────────────────────────────────────────────────────────────────────┤   │
│  │  optimizer_d.zero_grad()                                                   │   │
│  │  loss_d.backward()                                                         │   │
│  │  optimizer_d.step()                                                        │   │
│  └────────────────────────────────────────────────────────────────────────────┘   │
│                                                                                     │
│  ┌────────────────────────────────────────────────────────────────────────────┐   │
│  │ STEP 5: Generator (G) Forward Pass                                         │   │
│  ├────────────────────────────────────────────────────────────────────────────┤   │
│  │  5a. Generate Fake Image                                                   │   │
│  │      fake_face = G(audio)                             # [B, 3, 64, 64]    │   │
│  │      fake_lmarks = extract_lip_landmarks(fake_face)   # [B, 80]           │   │
│  │                                                                              │   │
│  │  5b. Discriminator Forward on Fake                                         │   │
│  │      d_fake_logits = D(fake_face, audio_emb, fake_lmarks)                 │   │
│  │      intermediate_features = D intermediate activations                    │   │
│  │                                                                              │   │
│  │  5c. Discriminator Forward on Real (for feature matching)                  │   │
│  │      d_real_logits = D(real_face, audio_emb, real_lmarks)                 │   │
│  │      real_features = D intermediate activations                            │   │
│  └────────────────────────────────────────────────────────────────────────────┘   │
│                                                                                     │
│  ┌────────────────────────────────────────────────────────────────────────────┐   │
│  │ STEP 6: Generator Loss Computation                                         │   │
│  ├────────────────────────────────────────────────────────────────────────────┤   │
│  │  6a. Adversarial Loss                                                      │   │
│  │      loss_adv = MSE(d_fake_logits, 1)                                      │   │
│  │                                                                              │   │
│  │  6b. L2 Feature Matching Loss                                              │   │
│  │      loss_l2_feat = L2(intermediate_features, real_features)               │   │
│  │                                                                              │   │
│  │  6c. L1 Pixel Loss                                                         │   │
│  │      loss_l1 = L1(fake_face, real_face)                                    │   │
│  │                                                                              │   │
│  │  6d. Speaker ID Loss (Softmax)                                             │   │
│  │      speaker_pred = aux_classifier(audio_emb)                              │   │
│  │      loss_softmax = CrossEntropy(speaker_pred, onehot)                     │   │
│  │                                                                              │   │
│  │  6e. Every 5 epochs:                                                       │   │
│  │      loss_perceptual = VGG_L2(fake_face, real_face) [perceptual loss]     │   │
│  │      loss_equiv = equivariance_loss(...)                                   │   │
│  │                                                                              │   │
│  │  6f. Every 10 epochs:                                                      │   │
│  │      loss_sync = MSE(fake_lmarks, real_lmarks) [lip-sync loss]             │   │
│  │                                                                              │   │
│  │  Total Loss:                                                               │   │
│  │    loss_g = loss_adv +                                                     │   │
│  │              l2_coef * loss_l2_feat +                                      │   │
│  │              l1_coef * loss_l1 +                                           │   │
│  │              softmax_coef * loss_softmax +                                 │   │
│  │              [percept_coef * loss_perceptual] +                            │   │
│  │              [equiv_coef * loss_equiv] +                                   │   │
│  │              [land_coef * loss_sync]                                       │   │
│  └────────────────────────────────────────────────────────────────────────────┘   │
│                                                                                     │
│  ┌────────────────────────────────────────────────────────────────────────────┐   │
│  │ STEP 7: Update Generator (Backward Pass)                                   │   │
│  ├────────────────────────────────────────────────────────────────────────────┤   │
│  │  optimizer_g.zero_grad()                                                   │   │
│  │  loss_g.backward()                                                         │   │
│  │  optimizer_g.step()                                                        │   │
│  └────────────────────────────────────────────────────────────────────────────┘   │
│                                                                                     │
│  ┌────────────────────────────────────────────────────────────────────────────┐   │
│  │ STEP 8: Logging & Checkpointing                                            │   │
│  ├────────────────────────────────────────────────────────────────────────────┤   │
│  │  - Log loss_g, loss_d, individual loss components                          │   │
│  │  - Every 10 epochs: Save checkpoint (G and D weights)                      │   │
│  │  - Every N batches: Visualize generated images (Visdom)                    │   │
│  └────────────────────────────────────────────────────────────────────────────┘   │
│                                                                                     │
└─────────────────────────────────────────────────────────────────────────────────────┘
```

---

## 4. Data Flow (Complete Pipeline)

```
┌──────────────────────────────────────────────────────────────────────────────────┐
│                          DATA PREPARATION PIPELINE                                │
├──────────────────────────────────────────────────────────────────────────────────┤
│                                                                                    │
│  RAW DATA (Video Files)                                                           │
│    ↓                                                                              │
│  [data_generator/face_detector.py]                                                │
│    ├─ Extract frames from video (using OpenCV)                                   │
│    ├─ Detect faces with Haar Cascade                                             │
│    ├─ Crop face regions                                                          │
│    └─ Align audio segments to video frames                                       │
│    ↓                                                                              │
│  [data_generator/preprocess_audio_frames.py]                                      │
│    ├─ Resample audio to 16kHz (if needed)                                        │
│    ├─ Extract STFT features or raw waveform                                      │
│    ├─ Normalize audio (DC removal, RMS normalization)                            │
│    └─ Clip to target length (16384 samples = 1 second)                           │
│    ↓                                                                              │
│  [generate_pickle.py]                                                             │
│    ├─ Create pickle files with:                                                  │
│    │  - Face image paths (train/val/test splits)                                 │
│    │  - Audio paths (corresponding wavefiles)                                    │
│    │  - Speaker IDs and metadata                                                 │
│    └─ Outputs: data/face_list.pkl, data/audio_list.pkl                          │
│    ↓                                                                              │
│  [scripts/dataset_builder.py - DataLoader]                                        │
│    ├─ Read face paths from pickle                                                │
│    ├─ Read audio waveform (16kHz mono)                                           │
│    ├─ Load corresponding face image                                              │
│    ├─ Load wrong face (random different speaker)                                 │
│    ├─ Normalize audio (DC removal, RMS norm)                                     │
│    ├─ Rescale face image to target size (64×64 or 128×128)                       │
│    └─ Return batch: {face, wrong_face, audio, onehot, audio_path}               │
│    ↓                                                                              │
│  TRAINING LOOP (as shown in Section 3)                                            │
│                                                                                    │
└──────────────────────────────────────────────────────────────────────────────────┘
```

---

## 5. Module Dependency Graph

```
┌─────────────────────────────────────────────────────────────────────────┐
│                        MODELS ARCHITECTURE                              │
├─────────────────────────────────────────────────────────────────────────┤
│                                                                          │
│  spectral_norm.py                                                       │
│    │                                                                    │
│    └─→ Wraps Conv layers with Spectral Normalization                  │
│                                                                          │
│  segan.py                                                               │
│    ├─ Saver                      [Checkpoint management]                │
│    ├─ Conv1DResBlock             [Dilated conv 1D: dilations 1,2,4,8]  │
│    ├─ GBlock                     [Encoder/Decoder 1D block]             │
│    ├─ DiscBlock                  [Discriminator block for audio]        │
│    ├─ Model (base class)         [Inherits save/load methods]           │
│    ├─ LayerNorm                  [Manual layer normalization]           │
│    ├─ G2Block                    [2D version for images]                │
│    └─ Discriminator (extends Model)  [Audio Encoder - SEGAN]            │
│        │                                                                │
│        └─ Returns: 128-dim audio embedding                              │
│                                                                          │
│  auxiliary_classifier.py                                                │
│    └─ Maps 128-dim audio embedding → 10-class speaker logits           │
│                                                                          │
│  generator.py (extends Model)                                            │
│    ├─ Uses: Discriminator (from segan.py) as audio encoder             │
│    ├─ Uses: auxiliary_classifier.py                                     │
│    ├─ Uses: GBlock, Conv1DResBlock (from segan.py)                     │
│    └─ Returns: Generated face image [B, 3, 64/128, 64/128]             │
│                                                                          │
│  discriminator.py / new_discriminator.py (extends Model)                │
│    ├─ Takes: Real/Fake face image + audio embedding + landmarks        │
│    └─ Returns: Real/Fake probability [B, 1]                            │
│                                                                          │
└─────────────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────────────┐
│                        SCRIPTS ARCHITECTURE                             │
├─────────────────────────────────────────────────────────────────────────┤
│                                                                          │
│  dataset_builder.py                                                     │
│    └─ DataLoader: Loads audio + face pairs from pickled lists          │
│                                                                          │
│  wav_functions.py                                                       │
│    ├─ Audio processing utilities (normalization, DC removal, etc.)      │
│    └─ Used by: dataset_builder, trainer                                 │
│                                                                          │
│  utils.py                                                               │
│    ├─ Weight initialization                                             │
│    ├─ Label smoothing                                                   │
│    ├─ Checkpoint saving                                                 │
│    └─ Logging utilities                                                 │
│                                                                          │
│  visualize.py                                                           │
│    └─ Visualization via Visdom server                                   │
│                                                                          │
│  trainer.py (MAIN TRAINING SCRIPT)                                      │
│    ├─ Imports: models/generator.py, models/new_discriminator.py        │
│    ├─ Imports: models/auxiliary_classifier.py                           │
│    ├─ Imports: dataset_builder.py, wav_functions.py                    │
│    ├─ Uses MediaPipe for landmark extraction                            │
│    ├─ Implements training loop (D-step, G-step)                         │
│    ├─ Computes multiple loss terms                                      │
│    ├─ Manages checkpointing                                             │
│    └─ Performs inference and FID metric computation                     │
│                                                                          │
│  trainer_original.py                                                    │
│    └─ Simpler baseline trainer (legacy)                                 │
│                                                                          │
│  data_generator/                                                        │
│    ├─ face_detector.py      [Extract frames & detect faces]            │
│    ├─ preprocess_audio_frames.py  [Normalize & resample audio]        │
│    ├─ get_data.py           [Fetch raw data]                           │
│    └─ (Used for data preparation, not training)                        │
│                                                                          │
└─────────────────────────────────────────────────────────────────────────┘
```

---

## 6. MediaPipe Landmark Extraction Flow

```
┌────────────────────────────────────────────────────────────────────────────────┐
│                    MEDIAPIPE LANDMARK EXTRACTION                               │
├────────────────────────────────────────────────────────────────────────────────┤
│                                                                                 │
│  Input: Face Image (64×64 or 128×128)                                          │
│    │                                                                            │
│    ├─→ [MediaPipe FaceMesh] ─→ 468 facial landmarks (x, y, z coordinates)    │
│    │                                                                            │
│    └─→ [Select Mouth Region] ─→ 40 mouth-focused landmarks (10-40)           │
│         ├─ Upper lip contour: landmarks 61-68 (8 points)                      │
│         ├─ Lower lip contour: landmarks 80-88 (9 points)                      │
│         ├─ Inner mouth: landmarks 13, 14, 17, 18 (4 points)                   │
│         └─ (Other relevant mouth landmarks)                                    │
│                                                                                 │
│    └─→ [Convert to 2D] ─→ 80 values (40 landmarks × 2 coordinates: x, y)     │
│         Shape: [B, 80]                                                         │
│                                                                                 │
│  Usage in Training:                                                             │
│    ├─ Every batch (D-step):                                                   │
│    │  - Extract landmarks from real_face, wrong_face, fake_face               │
│    │  - Pass to Discriminator as concatenated feature                         │
│    │                                                                            │
│    └─ Every 10 epochs (G-step, conditional):                                 │
│       - Compute lip-sync loss (MSE between real and fake landmarks)           │
│       - loss_sync = MSE(fake_lmarks, real_lmarks)                             │
│       - Encourages mouth shape matching between audio and visual               │
│                                                                                 │
└────────────────────────────────────────────────────────────────────────────────┘
```

---

## 7. Loss Terms Breakdown

```
┌─────────────────────────────────────────────────────────────────────────────────┐
│                         LOSS COMPUTATION TABLE                                  │
├──────────────────────────────────┬──────────┬──────────────────────────────────┤
│ Loss Term                        │ Computed │ Purpose                          │
├──────────────────────────────────┼──────────┼──────────────────────────────────┤
│ loss_adv (Adversarial)           │ Every    │ Fool discriminator into thinking │
│ MSE(D(fake), 1)                  │ batch    │ fake is real                     │
├──────────────────────────────────┼──────────┼──────────────────────────────────┤
│ loss_l2_feat (Feature Matching)  │ Every    │ Match intermediate discriminator │
│ L2(D_features_fake, D_features_  │ batch    │ features with real image         │
│    real)                         │          │                                  │
├──────────────────────────────────┼──────────┼──────────────────────────────────┤
│ loss_l1 (Pixel Loss)             │ Every    │ Ensure pixel-level similarity    │
│ L1(fake_face, real_face)         │ batch    │ to real face                     │
├──────────────────────────────────┼──────────┼──────────────────────────────────┤
│ loss_softmax (Speaker ID)        │ Every    │ Ensure generated image matches   │
│ CrossEntropy(speaker_pred,       │ batch    │ the input speaker (speaker ID    │
│              speaker_onehot)     │          │ classification)                  │
├──────────────────────────────────┼──────────┼──────────────────────────────────┤
│ loss_perceptual (VGG)            │ Every 5  │ Perceptual similarity using VGG  │
│ L2(VGG_features(fake),           │ epochs   │ features (high-level features)   │
│    VGG_features(real))           │          │                                  │
├──────────────────────────────────┼──────────┼──────────────────────────────────┤
│ loss_equiv (Equivariance)        │ Every 5  │ Ensure small audio changes lead  │
│ Measure consistency with         │ epochs   │ to consistent face changes       │
│ augmented audio                  │          │                                  │
├──────────────────────────────────┼──────────┼──────────────────────────────────┤
│ loss_sync (Lip-Sync / Landmarks) │ Every 10 │ Ensure mouth shape matches input │
│ MSE(fake_lmarks, real_lmarks)    │ epochs   │ audio (lip synchronization)      │
├──────────────────────────────────┼──────────┼──────────────────────────────────┤
│ Discriminator Loss:              │ Every    │ Distinguish real from fake       │
│ MSE(D_real, 1) +                 │ batch    │ images                           │
│ MSE(D_fake, 0) +                 │          │                                  │
│ MSE(D_wrong, 0) +                │          │                                  │
│ [land_coef * loss_sync]          │ (10 ep)  │                                  │
├──────────────────────────────────┼──────────┼──────────────────────────────────┤
│ Generator Loss (Total):          │ Every    │ Combined objective function      │
│ loss_adv +                       │ batch    │                                  │
│ l2_coef * loss_l2_feat +         │          │                                  │
│ l1_coef * loss_l1 +              │          │                                  │
│ softmax_coef * loss_softmax +    │          │                                  │
│ [percept_coef * loss_perceptual] │          │                                  │
│ [equiv_coef * loss_equiv] +      │          │                                  │
│ [land_coef * loss_sync]          │          │                                  │
└──────────────────────────────────┴──────────┴──────────────────────────────────┘

Loss Coefficients (tunable hyperparameters):
  - l1_coef      : Weight for pixel-level L1 loss
  - l2_coef      : Weight for feature matching L2 loss
  - softmax_coef : Weight for speaker ID classification loss
  - percept_coef : Weight for perceptual (VGG) loss (used every 5 epochs)
  - equiv_coef   : Weight for equivariance loss (used every 5 epochs)
  - land_coef    : Weight for landmark/lip-sync loss (used every 10 epochs)
```

---

## 8. Audio Processing Pipeline

```
┌────────────────────────────────────────────────────────────────────────────────┐
│                       AUDIO PREPROCESSING                                      │
├────────────────────────────────────────────────────────────────────────────────┤
│                                                                                 │
│  Raw Audio File (.wav)                                                          │
│    ├─ Sample rate: 16 kHz (standard)                                           │
│    ├─ Channels: Mono (1 channel)                                               │
│    └─ Duration: ~0.7 - 4.0 seconds                                             │
│         ↓                                                                       │
│  [Audio Normalization - wav_functions.py]                                       │
│    ├─ DC Removal (subtract mean)                                               │
│    ├─ RMS Normalization (scale to [-1, 1])                                     │
│    └─ Optional: Preemphasis filter                                             │
│         ↓                                                                       │
│  [Length Adjustment]                                                            │
│    ├─ Target length: 16384 samples (for 1 second at 16kHz)                     │
│    ├─ Adaptive length lookup: Uses power-of-2 values                           │
│    ├─ Padding: Zero-pad if shorter                                             │
│    ├─ Clipping: Trim if longer                                                │
│    └─ Fallback: 3072 for 0.7s audio                                            │
│         ↓                                                                       │
│  [Audio Augmentation - trainer.py] (Random, Probabilistic)                      │
│    ├─ Noise Addition (Gaussian white noise)                                    │
│    ├─ Gain Adjustment (volume scaling)                                         │
│    ├─ Reverb (Room impulse response)                                           │
│    └─ Pitch Shifting (optional)                                                │
│         ↓                                                                       │
│  Preprocessed Audio: [B, 1, 16384]                                             │
│    └─ Normalized to [-1, 1]                                                    │
│    └─ Ready for SEGAN Discriminator (audio encoder)                            │
│                                                                                 │
└────────────────────────────────────────────────────────────────────────────────┘
```

---

## 9. Complete Forward/Backward Pass (One Iteration)

```
┌──────────────────────────────────────────────────────────────────────────────┐
│                  ONE COMPLETE TRAINING ITERATION                             │
├──────────────────────────────────────────────────────────────────────────────┤
│                                                                               │
│  DISCRIMINATOR STEP                                                           │
│  ─────────────────                                                            │
│                                                                               │
│  1. Extract audio embedding:                                                 │
│     audio_emb = Discriminator(audio)        # [B, 128]                       │
│                                                                               │
│  2. Extract landmarks (MediaPipe):                                           │
│     real_lmarks = extract_landmarks(real_face)      # [B, 80]               │
│     wrong_lmarks = extract_landmarks(wrong_face)    # [B, 80]               │
│     fake_face = Generator(audio)                    # [B, 3, 64, 64]        │
│     fake_lmarks = extract_landmarks(fake_face)      # [B, 80]               │
│                                                                               │
│  3. Discriminator predictions:                                               │
│     d_real = D(real_face, audio_emb, real_lmarks)   # [B, 1]               │
│     d_wrong = D(wrong_face, audio_emb, wrong_lmarks) # [B, 1]              │
│     d_fake = D(fake_face, audio_emb, fake_lmarks)    # [B, 1]              │
│                                                                               │
│  4. Discriminator loss:                                                      │
│     loss_d = MSE(d_real, 1) +                                                │
│               MSE(d_fake, 0) +                                               │
│               MSE(d_wrong, 0)                                                 │
│                                                                               │
│  5. Backward pass (D only):                                                  │
│     loss_d.backward()                                                        │
│     optimizer_d.step()                                                       │
│                                                                               │
│  GENERATOR STEP                                                               │
│  ───────────────                                                              │
│                                                                               │
│  1. Generate fake image:                                                     │
│     fake_face = Generator(audio)                    # [B, 3, 64, 64]        │
│     fake_lmarks = extract_landmarks(fake_face)      # [B, 80]               │
│                                                                               │
│  2. Discriminator forward on fake and real:                                  │
│     d_fake_out = D(fake_face, audio_emb, fake_lmarks)                       │
│     d_real_out = D(real_face, audio_emb, real_lmarks)                       │
│     (Extract intermediate features for feature matching)                      │
│                                                                               │
│  3. Speaker ID prediction:                                                   │
│     speaker_logits = aux_classifier(audio_emb)      # [B, 10]               │
│                                                                               │
│  4. Loss computation:                                                        │
│     loss_adv = MSE(d_fake_out, 1)                                            │
│     loss_l2_feat = L2(D_feat_fake, D_feat_real)                              │
│     loss_l1 = L1(fake_face, real_face)                                       │
│     loss_softmax = CrossEntropy(speaker_logits, speaker_onehot)              │
│                                                                               │
│     [Every 5 epochs]                                                         │
│     loss_percept = VGG_L2(fake_face, real_face)                              │
│     loss_equiv = compute_equivariance(...)                                   │
│                                                                               │
│     [Every 10 epochs]                                                        │
│     loss_sync = MSE(fake_lmarks, real_lmarks)                                │
│                                                                               │
│     loss_g = loss_adv +                                                      │
│               l2_coef * loss_l2_feat +                                       │
│               l1_coef * loss_l1 +                                            │
│               softmax_coef * loss_softmax +                                  │
│               [percept_coef * loss_percept] +                                │
│               [equiv_coef * loss_equiv] +                                    │
│               [land_coef * loss_sync]                                        │
│                                                                               │
│  5. Backward pass (G only):                                                  │
│     loss_g.backward()                                                        │
│     optimizer_g.step()                                                       │
│                                                                               │
│  CHECKPOINTING & LOGGING                                                     │
│  ────────────────────────                                                     │
│                                                                               │
│  - Log losses to Visdom                                                      │
│  - Every 10 epochs: Save checkpoint                                          │
│  - Every N iterations: Generate sample images                                │
│  - Compute FID metric on validation set                                      │
│                                                                               │
└──────────────────────────────────────────────────────────────────────────────┘
```

---

## 10. Directory Structure with File Purposes

```
audio-to-face-generation/
│
├── models/                          # Neural network architectures
│   ├── __init__.py
│   ├── segan.py                     # SEGAN audio encoder (Discriminator + supporting blocks)
│   │   ├─ Saver class               ├─ Checkpoint save/load with JSON tracking
│   │   ├─ Conv1DResBlock            ├─ Dilated 1D convolutions [1,2,4,8]
│   │   ├─ GBlock                    ├─ Encoder/Decoder blocks with pooling
│   │   ├─ DiscBlock                 ├─ Discriminator strided conv blocks
│   │   ├─ Model (base class)        ├─ Provides save/load/load_pretrained
│   │   ├─ LayerNorm                 ├─ Manual layer normalization
│   │   ├─ G2Block                   ├─ 2D version of GBlock (for images)
│   │   └─ Discriminator (audio enc) ├─ Audio → 128-dim embedding
│   │
│   ├── generator.py                 # Image generator (wraps SEGAN encoder)
│   │   └─ Generator class           ├─ Audio embedding → face image [B, 3, 64/128, 64/128]
│   │                                ├─ Uses SEGAN Discriminator as audio encoder
│   │                                └─ Uses auxiliary_classifier for speaker ID loss
│   │
│   ├── discriminator.py             # Image discriminator (baseline)
│   │   └─ Discriminator class       ├─ Real/Fake image classification
│   │                                └─ Concatenates audio + image features
│   │
│   ├── new_discriminator.py         # Image discriminator (current)
│   │   └─ NewDiscriminator class    ├─ Real/Fake image classification
│   │                                ├─ Concatenates: image + audio + landmarks
│   │                                └─ Better with MediaPipe landmarks
│   │
│   ├── auxiliary_classifier.py      # Speaker ID classifier
│   │   └─ AuxiliaryClassifier       ├─ 128-dim embedding → 10-class speaker logits
│   │                                └─ Used for softmax loss in training
│   │
│   ├── spectral_norm.py             # Spectral Normalization wrapper
│   │   └─ SpectralNorm              ├─ Wraps Conv layers for Lipschitz constraint
│   │                                └─ Improves GAN training stability
│   │
│   └── __pycache__/
│
├── scripts/                         # Training and utility scripts
│   ├── __init__.py
│   ├── trainer.py                   # MAIN TRAINING SCRIPT
│   │   └─ Handles D-step, G-step, MediaPipe landmarks, multiple losses, checkpointing
│   │
│   ├── trainer_original.py          # Simpler baseline trainer (legacy)
│   │
│   ├── dataset_builder.py           # DataLoader for audio-face pairs
│   │   └─ Loads from pickled lists, returns batch: {face, wrong_face, audio, onehot}
│   │
│   ├── utils.py                     # Utility functions
│   │   ├─ Weight initialization
│   │   ├─ Label smoothing
│   │   ├─ Checkpoint saving (alternate to Saver)
│   │   └─ Logging utilities
│   │
│   ├── wav_functions.py             # Audio processing
│   │   ├─ DC removal
│   │   ├─ RMS normalization
│   │   ├─ Preemphasis filter
│   │   └─ Audio length adjustment
│   │
│   ├── visualize.py                 # Visualization via Visdom
│   │
│   ├── augmentate_data.py           # Data augmentation utilities
│   │
│   ├── generate_pickle.py           # Create pickled lists of file paths
│   │
│   ├── data_generator/              # Data preparation submodule
│   │   ├── __init__.py
│   │   ├── face_detector.py         ├─ Extract frames, detect/crop faces
│   │   ├── preprocess_audio_frames.py ├─ Resample, normalize audio
│   │   ├── get_data.py              ├─ Fetch raw data
│   │   └── __pycache__/
│   │
│   └── __pycache__/
│
├── config.yaml                      # Configuration (HARDCODED in dataset_builder.py)
│
└── PROJECT_DIAGRAM.md               # This file!
```

---

## 11. Key Hyperparameters & Configuration

```
┌─────────────────────────────────────────────────────────────────────┐
│                    KEY HYPERPARAMETERS                              │
├─────────────────────────────────────────────────────────────────────┤
│                                                                     │
│ Audio Configuration:                                                │
│  - Sample Rate: 16 kHz (samples/second)                            │
│  - Mono (1 channel)                                                │
│  - Typical Duration: 0.7 - 1.0 seconds                             │
│  - Samples per Clip: 16384 (1 second at 16 kHz)                    │
│                                                                     │
│ Image Configuration:                                                │
│  - Resolution: 64×64 or 128×128 pixels                             │
│  - Channels: 3 (RGB)                                               │
│  - Output activation: Tanh (range [-1, 1])                         │
│                                                                     │
│ Model Dimensions:                                                   │
│  - Audio Embedding: 128 dimensions (from SEGAN)                    │
│  - Speaker Classes: 10 (for classification loss)                   │
│  - Mouth Landmarks: 80 features (40 landmarks × 2 coords)          │
│                                                                     │
│ SEGAN Audio Encoder:                                                │
│  - Input: [B, 1, 16384]                                            │
│  - Kernel width: 31                                                │
│  - Feature maps: [64, 128, 256, 512]                               │
│  - Pooling: 4x per layer → 256x total downsampling                 │
│  - Output: [B, 128] (via FC layers)                                │
│                                                                     │
│ Loss Coefficients (tunable):                                        │
│  - l1_coef: Pixel loss weight (typical: 1.0-5.0)                   │
│  - l2_coef: Feature matching weight (typical: 0.1-1.0)             │
│  - softmax_coef: Speaker ID loss weight (typical: 0.5-1.0)         │
│  - percept_coef: VGG loss weight (typical: 0.1-1.0) [5 epoch]     │
│  - equiv_coef: Equivariance loss weight (typical: 0.1-0.5) [5 ep] │
│  - land_coef: Landmark/lip-sync loss weight (typical: 0.5-2.0)     │
│                                                                     │
│ Optimization:                                                       │
│  - Optimizer: Adam (typical β1=0.5, β2=0.9)                        │
│  - Learning Rate: 1e-3 to 1e-4 (typical)                           │
│  - Batch Size: 8, 16, or 32                                        │
│  - Number of Epochs: 100-1000                                      │
│                                                                     │
│ MediaPipe Landmarks:                                                │
│  - Total facial landmarks: 468 (MediaPipe FaceMesh)                │
│  - Selected mouth landmarks: 40 (upper/lower lip + inner)          │
│  - Per-landmark coords: x, y (2D projection)                       │
│  - Total landmark features: 80 (40 × 2)                            │
│                                                                     │
│ Checkpoint Saving:                                                  │
│  - Max checkpoints to keep: 5 (rolling list)                       │
│  - Save frequency: Every 10 epochs                                 │
│                                                                     │
└─────────────────────────────────────────────────────────────────────┘
```

---

## 12. Quick Reference: What Each File Does

| File | Purpose | Key Output |
|------|---------|------------|
| `segan.py` | Core architecture blocks (Conv1D, GBlock, DiscBlock) | Audio encoder (128-dim) |
| `generator.py` | Wraps audio encoder + image generator | Face image [B,3,64,64] |
| `new_discriminator.py` | Real/Fake classifier with audio+landmarks | Probability [B,1] |
| `auxiliary_classifier.py` | Speaker ID MLP | Speaker logits [B,10] |
| `dataset_builder.py` | DataLoader for audio-face pairs | Batch dict |
| `trainer.py` | Main training loop | Trained weights |
| `wav_functions.py` | Audio normalization | Normalized audio |
| `utils.py` | Utilities (init, checkpoint) | Helper functions |
| `data_generator/*` | Raw data preprocessing | Pickled path lists |

---

## 13. Inference Pipeline

```
┌──────────────────────────────────────────────────────────────────┐
│                    INFERENCE PIPELINE                            │
├──────────────────────────────────────────────────────────────────┤
│                                                                   │
│  Input: Audio file (.wav)                                        │
│    ↓                                                              │
│  [Load and Preprocess Audio]                                     │
│    ├─ Read 16kHz mono audio                                      │
│    ├─ Normalize (DC removal, RMS norm)                           │
│    ├─ Adjust length to 16384 samples                             │
│    └─ Shape: [1, 1, 16384]                                       │
│    ↓                                                              │
│  [Audio Embedding]                                                │
│    audio_emb = Discriminator(audio)  # [1, 128]                  │
│    ↓                                                              │
│  [Generate Face Image]                                            │
│    fake_face = Generator(audio)      # [1, 3, 64, 64]            │
│    ↓                                                              │
│  [Post-processing]                                                │
│    ├─ Denormalize from [-1, 1] to [0, 255]                       │
│    ├─ Convert from tensor to numpy                               │
│    ├─ Convert from CHW to HWC format                             │
│    └─ Save as PNG/JPG image                                      │
│    ↓                                                              │
│  Output: Generated face image (.png)                              │
│                                                                   │
└──────────────────────────────────────────────────────────────────┘
```

---

## Summary

This is a **Conditional Image GAN** that:
- **Encodes** audio using SEGAN's discriminator architecture
- **Generates** face images conditioned on audio embedding
- **Discriminates** real vs generated images using audio + image + landmark features
- **Optimizes** using multiple loss terms (adversarial, L1/L2, speaker ID, perceptual, equivariance, lip-sync)
- **Leverages** MediaPipe for visual landmark supervision (lip-sync)

The project follows a typical **GAN training pattern** with separate D and G steps, checkpoint management, and multi-loss optimization for high-quality audio-to-visual synthesis.
