# Real-Time Live Concert-to-Studio Audio Alignment on Edge Neural Accelerators via Hall-Invariant Distillation, Per-Artist Spectral Whitening, and Evolutionary Tracking

**Mert Yentur** · Technical Report · December 2026  
**Code & Demo:** [github.com/vampthedge/live-song-tracker](https://github.com/vampthedge/live-song-tracker) · **Web Edition:** [vampthedge.github.io/live-song-tracker/paper.html](https://vampthedge.github.io/live-song-tracker/paper.html) · **License:** MIT

---

## Abstract

Tracking a live concert recording against an artist's studio catalog in real time—identifying both *which* song is playing and the *exact studio timestamp* for synchronized lyric display—breaks conventional acoustic fingerprinting. Across 600 live 10 s windows sampled from six full concerts, Shazam's landmark fingerprinting identifies the correct song on only **11.3%** of windows (**5.0%** across four unseen-artist concerts), returning no match on **86.8%** of queries because live room acoustics, crowd noise, tempo drift, and altered instrumentation destroy studio time-frequency constellations.

While dense self-supervised music encoders such as `PupuM2D-Large` (307M parameters, 919 MB CoreML) paired with a temporal evidence tracker lift recognition to **68.3%** on those same 600 windows, deploying that baseline directly on mobile hardware is impractical: on an iPhone 16 Pro Max it requires **1,165.5 ms** per 10 s window (`396.5 ms` on desktop Apple Neural Engine), pushes the device to `thermalEnd: "serious"`, stores 8,192-dimensional embeddings per 0.48 s frame, and reaches only **53.6%** accuracy with a **55.4 s** median lock-on delay on an unseen real-crowd phone recording (Zurich Hallenstadion).

We present four compounding, strictly out-of-distribution validated improvements—(1) **per-window z-score normalization and release rules** found via parallel genetic search, (2) **zero-training per-artist PCA whitening** ("All-but-the-Top", `8192D → 128D`, **64×** smaller index), (3) **synthetic concert-hall knowledge distillation** into `LivePupuSmall` (30.1M params, **73.0 MB** fp16 CoreML, **53.2 ms** ANE, MIT) and `LivePupuTiny` (**21.9 MB**, **26.0 ms** ANE), trained exclusively on studio recordings from seven artists with zero live audio, and (4) **LLM-guided code evolution (OpenEvolve 0.4.1)** discovering five new sequential tracking mechanisms—combined with an adaptive `3.0 s → 12 s` inference cadence. On the unseen Zurich Hallenstadion real-crowd recording, `LivePupuSmall + PCA128 + win_z` reaches **89.7%** in-song accuracy (**+36.1 pts** over baseline, **+9.8 pts** above its own `12.6×` larger teacher) and **21.4 s** median pickup (**2.6×** faster) with **0 s** wrong lyrics and **0.0%** cold-start error. Under a safety-first production operating point evolved with OpenEvolve across six completely unseen-artist concerts (77 songs), the system follows **77/77 (100.0%)** songs, cuts wrong-lyric duration by **32%** (**0 s** wrong on 5/6 shows), and executes only **~821 CoreML calls per concert** (**~0.8%** average ANE duty cycle, `< 0.5%` iPhone battery over 2 hours).

---

## 1. Introduction

Real-time live lyric following requires solving a harder problem than standard song identification. Given a continuous audio stream captured by a smartphone microphone inside an arena or festival, a system must:

1. **Identify the active song** among the artist's studio catalog (typically 10–30 tracks) under severe acoustic degradation—in our real-crowd phone recording from Zurich Hallenstadion, **83%** of acoustic energy lies between 60–120 Hz while frequencies above 500 Hz are attenuated by **20–30 dB** relative to studio masters.
2. **Localize the sub-second studio timestamp** despite repeated choruses, extended live intros/outros, crowd sing-alongs, and ±10–16% live tempo fluctuations.
3. **Abstain reliably** during between-song banter, applause, medleys, and uncatalogued cover songs, where displaying wrong lyrics degrades user trust far more than displaying nothing.
4. **Run continuously on-device for 2+ hours** within strict mobile thermal, memory, storage, and battery budgets, without relying on venue Wi-Fi or cellular connectivity.

Classic audio fingerprinting systems such as Shazam (Wang, 2003) achieve remarkable precision and sub-second lookup across millions of studio masters by hashing pairs of spectral peak landmarks. However, constellation hashing assumes near-identical time-frequency peak geometry between query and reference—an assumption violated systematically by live performances. Conversely, large self-supervised music representation models such as `PupuM2D-Large` (Gu et al., 2026) capture semantic and harmonic structure that survives live performance distortion, but their parameter counts (307M), embedding dimensionality (8,192D per 0.48 s segment), and inference latency make continuous mobile deployment thermally unsustainable.

This paper documents an end-to-end systems and modeling investigation built on top of `live-song-tracker`. Rather than relying on a single intervention, we evaluate a sequence of orthogonal improvements spanning **representation geometry**, **domain-robust model distillation**, **evolutionary sequential decoding**, and **adaptive edge scheduling**, all verified under strict artist-disjoint held-out evaluation splits.

---

## 2. Problem Formulation & Evaluation Protocol

### 2.1 Embedding and Diagonal Alignment

Audio is sampled at 24 kHz mono and segmented into 10 s windows ($240{,}000$ samples). The encoder maps each 10 s window to 250 frame vectors (25 Hz), averaged in non-overlapping blocks of 12 frames into $K = 20$ half-second **"sticks"** ($\Delta t_{\text{stick}} = 0.48\text{ s}$; the trailing 10 frames are dropped). Each studio track $m \in \{1, \dots, M\}$ is pre-embedded once into a sequence $S_m \in \mathbb{R}^{L_m \times d}$ of unit-normalized sticks.

Every $\Delta t$ seconds (nominally 3.0 s, corresponding to $\text{shift} = 6$ sticks), the latest 10 s live window produces $Q \in \mathbb{R}^{K \times d}$. The single-window alignment score at candidate studio start position $p \in \{0, \dots, L_m - K\}$ is the mean cosine similarity along the $K$-stick diagonal:

$$a_m(p) = \frac{1}{K} \sum_{k=0}^{K-1} \langle Q_k,\; S_{m,\,p+k} \rangle$$

Because songs repeat sections (verses, choruses) and live windows are noisy, single-window maxima jump erratically. A temporal **evidence tracker** maintains an array $E_m \in \mathbb{R}^{L_m - K + 1}$ per song, shifting prior evidence forward by $\text{shift}$ sticks at each step, decaying it by $\gamma \in (0, 1)$, and accumulating the normalized alignment scores.

### 2.2 Benchmark Corpus and Strict Zero-Leakage Splits

We evaluate across **13 full-length live concerts** (192 catalogued songs spanning rock, metal, pop, hip-hop, worship, Spanish rock, and Turkish rock), including both soundboard/broadcast concert mixes and a real smartphone-in-the-crowd arena recording (**Zurich Hallenstadion**, Papa Roach, 2026).

To prevent overfitting and data leakage, all artists and shows were strictly partitioned prior to optimization or training:

| Split | Used For | Artists / Concerts | Scope |
|---|---|---|---|
| **GA Train** | Pillar 1–2 (23-knob GA search) | Bad Omens, Chris Tomlin, Dua Lipa, Falling in Reverse, Gripin, Imagine Dragons, Papa Roach (Resurrection), Travis Scott | 8 shows, 123 songs |
| **GA Blind Test** | Pillar 1–2 held-out verification | Papa Roach (**Zurich Hallenstadion** + Hellfest), Ice Nine Kills, Juanes (Spanish), Marilyn Manson (Antwerp) | 5 shows, 69 songs |
| **Distillation Train** | Pillar 3 (`LivePupuSmall` / `LivePupuTiny`) | Studio recordings *only* from 7 artists (Bad Omens, Chris Tomlin, Dua Lipa, Falling in Reverse, Gripin, Imagine Dragons, Travis Scott) | **2,747 studio clips; 0 live audio** |
| **OpenEvolve Train** | Pillar 4 (LLM code evolution) | 7 concerts from the 7 distillation-train artists | 7 shows, 115 songs |
| **Strict Unseen-Artist Test** | Pillar 3–4 blind evaluation | Papa Roach (Hallenstadion, Hellfest, Resurrection), Ice Nine Kills, Juanes, Marilyn Manson (Antwerp) | **6 shows, 4 unseen artists, 77 songs** |

Crucially, **zero live audio from any artist** was used to train `LivePupuSmall` or `LivePupuTiny`, and the **6 unseen-artist test concerts** were never touched during model distillation, GA search, or OpenEvolve optimization.

### 2.3 Evaluation Metrics

Every live show is replayed causally from start to finish with ground-truth song boundaries (and uncatalogued covers marked separately):

- **In-Song Right %:** Fraction of in-song evaluation steps where the tracker actively displays (`sure = True`) the correct song.
- **Median Pickup Delay (s):** Median elapsed time from the start of a catalogued song until the tracker locks onto and displays that song.
- **Wrong Lyrics (`wrNew`, s):** Total seconds during a concert where the tracker displays an incorrect song.
- **Cold-Start Wrong %:** Error rate across simulated cold starts launched every 15 s inside songs (evaluating the first 43 s of listening with zero prior state).
- **Cover False-Loads:** Number of uncatalogued cover songs during which the tracker falsely locks onto a catalogued studio track.
- **Songs Followed:** Fraction of catalogued songs in the setlist that the tracker successfully locks onto during the show.

---

## 3. Baseline Evaluation & Comparison with Shazam

Before optimizing our neural pipeline, we benchmarked **Shazam** against our **v1** `PupuM2D-Large` baseline across **six complete live concerts** (7,232 total in-song 3 s steps across 83 songs). Because Shazam's public recognition endpoint rate-limits queries to ~3 requests/minute, we sampled **100 evenly spaced 10 s windows per concert** (600 live 10 s clips total, 16 kHz mono WAV via `shazamio`) and scored both Shazam and the v1 baseline on those exact 600 windows (as well as scoring v1 on all 7,232 steps).

> **Methodological Scope Note:** Shazam solves an *open-world* identification problem over a multi-million-track global catalog using acoustic landmark constellation hashing, whereas `live-song-tracker` operates in a *closed-set* per-artist regime (10–18 studio songs per concert) and additionally outputs continuous sub-second studio timestamps. This comparison is therefore not a claim of a drop-in replacement for global music discovery; rather, it empirically quantifies why acoustic landmark fingerprinting cannot serve as the engine for live concert lyric tracking even when given full 10 s clips.

![Shazam vs. v1 Baseline vs. LivePupuSmall across 6 live concerts](figures/fig1_shazam_comparison.png)

*Figure 1: Left — Per-concert in-song song recognition rate across six full concerts (`*` denotes artists completely unseen during `LivePupuSmall` distillation and OpenEvolve optimization). Right — Outcome breakdown across all 600 sampled 10 s live windows: Shazam returns no match on 86.8% of live windows (93.8% on the four unseen-artist concerts).*

### Table 1: Six-Concert Comparison — Shazam vs. v1 Baseline vs. Upgraded System

| Concert (`*` = Unseen Artist) | Songs | In-Song Steps | Shazam Right / Wrong / None (100 steps) | v1 Baseline ≥0.25 Right / Wrong / None (same 100 steps) | v1 Always-Pick (same 100) | `LivePupuSmall` + PCA128 + `win_z` (Full-Show Strict)† |
|---|---:|---:|---:|---:|---:|---:|
| Bad Omens | 18 | 1,389 | 27.0% / 6.0% / 67.0% | 71.0% / 9.0% / 20.0% | 81.0% | 67.7% (19.0 s pickup) |
| Falling in Reverse | 14 | 1,226 | 21.0% / 0.0% / 79.0% | 70.0% / 0.0% / 30.0% | 88.0% | 76.7% (17.0 s pickup) |
| Ice Nine Kills* | 12 | 999 | 12.0% / 2.0% / 86.0% | 77.0% / 9.0% / 14.0% | 82.0% | **82.0%** (12.5 s pickup) |
| Marilyn Manson, Antwerp* | 15 | 1,534 | **0.0%** / 0.0% / **100.0%** | 67.0% / 0.0% / 33.0% | 85.0% | **77.2%** (28.0 s pickup) |
| Papa Roach, Hellfest 2026* | 14 | 1,232 | **1.0%** / 1.0% / **98.0%** | 61.0% / 1.0% / 38.0% | 72.0% | **73.6%** (16.0 s pickup) |
| Papa Roach, Resurrection* | 10 | 852 | **7.0%** / 2.0% / **91.0%** | 64.0% / 0.0% / 36.0% | 78.0% | **72.6%** (20.5 s pickup) |
| **Mean (All 6 Shows, 600 clips)** | **83** | **7,232** | **11.3% / 1.8% / 86.8%** | **68.3% / 3.2% / 28.5%** | **81.0%** | **75.0%** |
| **Mean (4 Unseen-Artist Shows\*)** | **51** | **4,617** | **5.0% / 1.3% / 93.8%** | **67.3% / 2.5% / 30.3%** | **79.3%** | **76.4%** |

*†Protocol note: The Shazam benchmark (`shazam_compare.py`) evaluates the baseline with a single-step `evidence ≥ 0.25` gate and fp32 embeddings, whereas the upgraded `LivePupuSmall + PCA128 + win_z` column is evaluated under the stricter full-show phone-replay protocol (int8-quantized studio libraries, third-octave hall input balance, and multi-step confirmation streak).*

**Failure mode analysis of acoustic fingerprinting on live audio:**
1. **Catastrophic recall collapse:** Shazam fails to return *any* match on **86.8%** of live 10 s windows (and **100.0%** on Marilyn Manson Antwerp, **98.0%** on Papa Roach Hellfest).
2. **Live-album leakage & hallucinatory false matches:** On Bad Omens, several of Shazam's 27% hits matched previously released *live* albums (`ARTIFICIAL SUICIDE (LIVE 2024)`, `JUST PRETEND (LIVE 2024)`) rather than studio masters. On Papa Roach, its rare false matches included completely unrelated artists (*Hank Williams — Hey, Good Lookin'* at Hellfest; *James Brown — Papa Don't Take No Mess* at Resurrection Fest).
3. **No studio timestamp alignment:** Even when Shazam identifies a song title, it provides no continuous, tempo-tolerant mapping to the studio track's lyric timeline.

---

## 4. Compounding System Improvements

Although the v1 `PupuM2D-Large` baseline outperformed Shazam by **+57 percentage points**, real-world mobile benchmarking exposed four severe bottlenecks: (i) **919 MB** on-disk CoreML footprint and **1,165.5 ms** iPhone 16 Pro Max ANE latency triggering `thermalEnd: "serious"`, (ii) **8,192D** per-stick studio libraries consuming excessive memory and bandwidth, (iii) slow **55.4 s** median pickup and **19.5%** cold-start error on real crowd-recorded arena audio (Zurich Hallenstadion), and (iv) vulnerability to hub songs and cover false-loads. We resolved these through four compounding upgrades.

### 4.1 Pillar 1: Per-Window Z-Score Normalization & Release Rules (Parallel GA)

In the baseline tracker, raw cosine similarity thresholds (`evidence ≥ 0.25`) are brittle across venues and genres: an acoustic worship set, a broadcast festival feed, and a bass-heavy arena phone recording exhibit vastly different similarity baselines and variance. Moreover, the baseline's running song-background estimator required several steps to warm up, causing a **19.5%** cold-start error rate, while holding hysteresis even when unsure (`hold_unsure = True`) trapped the tracker on incorrect initial picks.

We conducted a **classical parallel genetic algorithm** over a 23-parameter tracker configuration space (population = 48, 25 generations = 1,200 evaluations across 10 CPU workers) strictly on the 8-show training split. Three design changes accounted for the bulk of the gain:

- **Per-window z-scoring (`win_z`):** At each step $t$, alignment scores across *all* sticks of *all* songs in the setlist are standardized jointly:
  $$z_{m}(p) = \frac{a_m(p) - \mu_t}{\sigma_t + \epsilon}$$
  where $\mu_t, \sigma_t$ are the global mean and standard deviation across the concatenated setlist score vector. This auto-calibrates venue acoustics, microphone coloration, and cold starts from step 1.
- **Faster exponential decay ($\gamma = 0.80$ vs. $0.90$):** Accelerates recovery after song transitions and live intro divergences.
- **Edge release & free-until-sure hysteresis:** Jump hysteresis is active *only* while `sure = True` and at least 4 sticks away from the end of the current studio song (`edge_release`), preventing the tracker from parking on outro magnets.

On the blind Zurich Hallenstadion test show, this tracker alone raised in-song accuracy from **53.6% → 67.9% (+14.3 pts)**, cut median pickup from **55.4 s → 33.7 s (−21.7 s)**, and reduced cold-start error from **19.5% → 2.4%**.

### 4.2 Pillar 2: Zero-Training Per-Artist PCA Whitening (`8192D → 256D / 128D`)

Self-supervised audio representations exhibit strong anisotropy: within a single artist's discography, the top few principal components encode shared instrumentation, vocal timbre, mastering loudness, and room coloration rather than moment-to-moment musical identity. Inspired by "All-but-the-Top" post-processing (Mu & Viswanath, 2018) and spectral whitening, we compute an economy SVD once server-side per artist over all studio sticks $X \in \mathbb{R}^{N \times D}$ (< 1 s on CPU):

1. Center: $X_c = X - \bar{x}$, compute $X_c = U \Sigma V^\top$.
2. Drop the top $k = 3$ principal components (shared artist/hall boom) and retain the next $d \in \{128, 256\}$ components $V_{3:3+d}$.
3. Whiten singular values by $\Sigma_{3:3+d}^{-\alpha}$ with $\alpha = 0.5$:
   $$P = V_{3:3+d}\,\text{diag}\!\left((\sigma_i + 10^{-2})^{-0.5}\right) \in \mathbb{R}^{D \times d}$$
4. Project and $L_2$-normalize both studio sticks and incoming live sticks: $\hat{z} = \text{unit}((x - \bar{x}) P)$.

Shipping $P$ adds only **131 KB** (`256 × 128` fp32) per setlist package while shrinking every concert's on-device studio library by **32×–64×** (`8192D → 256D / 128D`). Across the 5 blind held-out test concerts (69 songs), zero-training PCA whitening immediately increased songs followed from **66/69 → 69/69**, cut median pickup delay from **48.9 s → 18.3 s**, and pushed Zurich Hallenstadion accuracy to **74.2%** with **0.0%** cold-start error.

### 4.3 Pillar 3: Synthetic Concert-Hall Distillation (`LivePupuSmall` & `LivePupuTiny`)

To eliminate mobile thermal throttling and shrink the 919 MB `PupuM2D-Large` model without losing live-audio robustness, we distilled the teacher's top-256 PCA representation into two compact, commercially clean (MIT-licensed) `spellbrush/PupuM2D` student architectures: **`LivePupuSmall`** (30.1M parameters, **73.0 MB** fp16 CoreML) and **`LivePupuTiny`** (**21.9 MB** fp16 CoreML).

**Strict studio-only training:** The students were fine-tuned exclusively on **2,747 clean 10 s studio clips from 7 training artists** (zero live audio from any concert, and zero studio or live audio from Papa Roach, Marilyn Manson, Ice Nine Kills, or Juanes). On every training batch, each clean clip is paired with a synthetically degraded **"concert-hall-ruined"** copy incorporating:
- simulated arena reverb,
- boomy low-frequency EQ coloration mimicking crowd phone microphones,
- additive crowd noise,
- small pitch jitter, and
- SpecAugment time-frequency masking.

Using a combined distillation and contrastive InfoNCE objective, the student learns to map both clean studio audio and acoustically ruined audio onto the teacher's clean top-256 PCA stick targets. Exported to ANE-optimized fp16 CoreML `.mlpackage` format, the models achieve **`0.999917`** (`LivePupuSmall`) and **`0.999969`** (`LivePupuTiny`) cosine parity against PyTorch fp32.

![Live-hall distillation training curves](figures/fig4_distillation_curves.png)

*Figure 2: Left — Student cosine similarity to the 919 MB `PupuM2D-Large` teacher across 18 epochs on clean studio and synthetically hall-ruined audio. Right — Zero-shot generalization to the unseen Zurich Hallenstadion real-crowd concert: by epoch 1, `LivePupuSmall` surpasses the `PupuM2D-Large + PCA128` teacher (79.9%), converging to **89.7%**.*

Remarkably, **`LivePupuSmall` outperforms its own 12.6× larger teacher on real unseen concert audio (`89.7%` vs. `79.9%`, +9.8 pts)** while running **7.45× faster** on Apple Neural Engine (`53.2 ms` vs. `396.5 ms`). Distilling hall-invariance explicitly into the encoder produces a representation better matched to smartphone arena recordings than a 10× larger model trained solely on studio/clean audio.

### 4.4 Pillar 4: LLM-Guided Code Evolution (OpenEvolve 0.4.1)

While `LivePupuSmall + PCA128 + win_z` maximized single-show recall (`89.7%` on Hallenstadion), production lyric display demands a stricter safety envelope: zero false-positive lyric flashes on covers, applause, or song transitions across diverse genres. Starting from a safety-oriented adaptive-streak baseline (`AdaptiveWinZTracker`, requiring 1 step for slam-dunk peaks `conf ≥ 5.0σ, margin ≥ 2.0σ` and 2 consecutive steps for normal peaks `conf ≥ 4.0σ, margin ≥ 1.2σ`), we ran **OpenEvolve 0.4.1**—real LLM-in-the-loop code evolution using 4-island MAP-Elites and a 65% Gemini Flash / 35% Gemini Pro ensemble performing full-class Python rewrites—on the 7-show training split (100 iterations in 8m 18s), evaluated blindly on the **6 completely unseen-artist concerts (77 songs)**.

OpenEvolve independently discovered **five algorithmic mechanisms** that generalize cleanly out-of-distribution:

| # | Evolved Mechanism | Production Value | Algorithmic Role |
|---|---|---|---|
| 1 | **Tempo-tolerant Viterbi `±1`** | `tempo_penalty = 0.25` | Replaces rigid shift lookup with $\max\bigl(E[\text{shift}],\; E[\text{shift}\!\pm\!1] - 0.25\bigr)$, tolerating ±16% live tempo drift without blurring evidence. |
| 2 | **Per-song hubness bias** | `hub_weight = 0.25` | Subtracts $\max(0, \bar{a}_m - \mu_t) \cdot 0.25$ before z-scoring, suppressing generic "hub" songs during crowd noise or covers. |
| 3 | **Soft played-song prior** | `threshold = 60` sticks, `penalty = 0.5` | Applies a mild `-0.5` penalty when considering an already-played song as a *new* entry, reducing false re-triggers without blocking encores. |
| 4 | **Capped transition weight** | `weight_cap = 2.5` | Evaluates new-song candidates using $\min(w, 2.5)$ so saturated evidence weight from a long previous song does not dilute fresh transitions. |
| 5 | **Quiet-window decay + cold margin** | `quiet_decay = 0.35`, `+0.20σ` | Decays `weight` and `evidence` by $0.35\times$ during quiet/applause breaks while requiring a slightly higher cold-start margin. |

---

## 5. Experimental Results & Ablations

### 5.1 Compounding Progression on Unseen Real-Crowd Audio (Zurich Hallenstadion)

![Step-by-step ablation on Zurich Hallenstadion](figures/fig2_ablation_progression.png)

*Figure 3: Compounding improvements on the blind Zurich Hallenstadion real-crowd recording (unseen artist).*

| Stage | CoreML Size | ANE Latency (10 s) | Library Dim | Hallenstadion Right % | Hallenstadion Pickup | Hallenstadion Wrong / Cold Err |
|---|---:|---:|---:|---:|---:|---:|
| **0. v1 Baseline** (`PupuM2D-Large`) | 919.0 MB | 396.5 ms | 8192D (1×) | 53.6% | 55.4 s | 0 s / 19.5% |
| **1. + Parallel GA** (`win_z` + release rules) | 919.0 MB | 396.5 ms | 8192D (1×) | 67.9% (+14.3) | 33.7 s (−21.7 s) | 0 s / 2.4% |
| **2. + PCA Whitening** (drop top-3, zero training) | 919.0 MB | 396.5 ms | **256D (32×)** | 74.2% (+20.6) | 22.9 s (−32.5 s) | 0 s / **0.0%** |
| **3. `LivePupuTiny` (MIT)** + PCA128 + `win_z` | **21.9 MB (42×)** | **26.0 ms (15.4×)** | **128D (64×)** | 77.1% (+23.5) | 30.2 s (−25.2 s) | 0 s / **0.0%** |
| **4. `LivePupuSmall` (MIT)** + PCA128 + `win_z` | **73.0 MB (12.6×)** | **53.2 ms (7.45×)** | **128D (64×)** | **89.7% (+36.1)** | **21.4 s (2.6×)** | **0 s / 0.0%** |
| **5. + OpenEvolve v2** (safety-first prod tracker)‡ | **73.0 MB (12.6×)** | **53.2 ms** (`~821` calls) | **128D (64×)** | 74.6% (3s ref) / 71.4% (adapt) | 29.5 s (6-show mean) | **0 s wrong on 5/6 unseen shows**, **77/77 (100%)** followed |

*‡Precision–recall operating point note: Stage 4 uses the faster single-gate `win_z` operating point (maximizing in-song coverage on Hallenstadion), whereas Stage 5 evolves the conservative `AdaptiveWinZTracker` (adaptive 1/2-step confirmation streak + stricter σ margins) specifically to minimize wrong-lyric duration (`−32% wrNew`) and cover false-loads across all six unseen-artist shows.*

### 5.2 On-Device Model Size–Speed–Accuracy Frontier

![On-Device Deployment Frontier](figures/fig3_deployment_pareto.png)

*Figure 4: Model size (bubble area), Apple Neural Engine latency per 10 s window (log scale), and unseen Zurich Hallenstadion accuracy. `LivePupuSmall` strictly Pareto-dominates both the 919 MB teacher and frozen mid-size baselines.*

### 5.3 Generalization Across All 13 Concerts (Genres, Languages & Unseen Artists)

![Per-concert accuracy and lock-on speed across all 13 concerts](figures/fig5_all13_concerts.png)

*Figure 5: Before-and-after accuracy (left) and median lock-on delay (right) across all 13 concerts, separating the 6 completely unseen-artist concerts (`*`, top) from the 7 training-artist concerts (whose live concert audio remained unseen during model distillation, bottom). Every single concert improves simultaneously in accuracy and lock-on speed, including non-English performances (Juanes — Spanish: 76.0%; Gripin — Turkish: 90.2%), pop (Dua Lipa: 78.9%), hip-hop (Travis Scott: 70.6%), and worship (Chris Tomlin: 59.7%).*

### 5.4 OpenEvolve Safety Progression on 6 Unseen-Artist Concerts

| Metric (6 Completely Unseen-Artist Shows, 77 Songs) | `AdaptiveWinZTracker` (Pre-Evolution) | OpenEvolve v1 (100 iters, 6m 48s) | **OpenEvolve v2 (100 iters, 8m 18s)** |
|---|---:|---:|---:|
| **Songs followed** | 76 / 77 (98.7%) | **77 / 77 (100.0%)** | **77 / 77 (100.0%)** |
| **Wrong-lyric duration (`wrNew`)** | 237 s | 195 s (−18%) | **162 s (−32%; `0 s` on 5/6 shows)** |
| **Cover false-loads** | 4 | **3** | **3 (`0` on Hallenstadion, Hellfest, Juanes, Manson)** |
| **In-song right %** | 72.1% | 70.7% | 71.0% |
| **Whole-show median pickup delay** | 28.4 s | 29.8 s | 29.5 s (`16.5 s` on Ice Nine Kills) |
| **Cold-start wrong %** | 4.3% | **3.1%** | 4.1% (`0.0%` on Hallenstadion & Manson) |

---

## 6. On-Device Latency, Adaptive Cadence & Thermal/Battery Analysis

Running `PupuM2D-Large` (919 MB) on an iPhone 16 Pro Max ANE took **1,165.5 ms** median (**1,557.9 ms** p90) per 10 s window—over a third of every 3 s step—pushing the handset to `thermalEnd: "serious"`. By contrast, `LivePupuSmall` (73.0 MB) runs in **53.2 ms** on M5 Pro ANE (~60–80 ms on iPhone ANE), leaving over 97% idle headroom even at a constant 3 s cadence.

We further investigated whether **adaptive cadence** (`3.0 s` while searching → `12.0 s` once settled inside a song), **faster 1.5 s searching**, or **recency weighting** across the 20 sticks (`0.35 → 1.65`) improves responsiveness per unit of ANE compute. Evaluated across three unseen-artist shows (`hallenstadion_2026`, `hellfest_2026`, `ice_nine_kills_live`; 35 songs) with exact CoreML inference counting:

![OpenEvolve safety gains and Cadence vs Battery Pareto frontier](figures/fig6_openevolve_cadence.png)

*Figure 6: Left — OpenEvolve wrong-lyric reduction across 6 unseen-artist concerts. Right — CoreML inference count per concert vs. median pickup delay across cadence and decay configurations.*

| Configuration (3 Unseen-Artist Shows, 35 Songs) | Calls / Show | Median Pickup | Right % | Wrong (`wrNew`) | Covers | Hallenstadion (Delay / Right / Wr / Cov) |
|---|---:|---:|---:|---:|---:|---|
| `3.0s` const, `full20`, $\gamma=0.80$ *(v2 ref)* | 1,292 | 24.5 s | 73.6% | **0 s** | **1** | `34.9 s` / `74.6%` / `0 s` / `0` |
| **`3.0s → 12s` adapt, `full20`, $\gamma=0.80$ *(Production)*** | **821** | 24.5 s | 72.5% | 22 s | **1** | `34.9 s` / `71.4%` / `0 s` / `0` |
| `1.5s → 12s` adapt, `full20`, $\gamma=0.80$/3s | 1,413 | 23.9 s | 73.9% | **0 s** | **1** | `34.5 s` / `74.7%` / `0 s` / `0` |
| `1.5s → 12s` adapt, `recency`, $\gamma=0.80$/3s | 1,434 | 23.9 s | 73.6% | **0 s** | **1** | `34.5 s` / `74.2%` / `0 s` / `0` |
| `3.0s` const, `recency`, $\gamma=0.80$ | 1,292 | 24.5 s | 74.3% | 3 s | **1** | `34.9 s` / `76.7%` / `0 s` / `0` |
| `3.0s → 12s` adapt, `recency`, $\gamma=0.70$ | **789** | **19.6 s** | **75.9%** | 84 s | 2 | `28.9 s` / `77.6%` / `0 s` / `1` |
| `3.0s → 12s` adapt, `recency`, $\gamma=0.64$ | **784** | **16.9 s** | **76.4%** | 72 s | 3 | `22.7 s` / `79.4%` / `0 s` / `2` |

**Key edge-deployment findings:**
1. **Halving the search period (`3.0 s → 1.5 s`) is wasteful:** Once decay is properly time-scaled ($\gamma^{\Delta t / 3.0}$), 1.5 s scanning saves only **0.6 s** of median pickup while burning **+75% more CoreML calls** (`821 → 1,434`), predominantly during between-song crowd breaks.
2. **Sub-1% ANE duty cycle:** The adaptive `3.0 s → 12 s` schedule executes only **~821 CoreML calls per concert**—roughly **~57 s of cumulative ANE compute** over a 2-hour show (**~0.8%** average ANE duty cycle, `< 0.5%` iPhone battery).
3. **Zero-cost speed dial:** Recency weighting (`0.35 → 1.65`) paired with lower decay ($\gamma = 0.64$) cuts Hallenstadion pickup to **22.7 s** (`79.4%` right) at *fewer* calls (`784`), providing a clean, battery-free user knob along the speed–safety Pareto frontier.

---

## 7. Limitations & Threats to Validity

- **Closed-set catalog requirement:** Unlike Shazam's open-world catalog, the system requires the performing artist's studio recordings (or pre-computed 128D PCA stick libraries) ahead of time. Uncatalogued covers, improvised jams, and medleys are intentionally abstained from rather than identified.
- **Acoustic and venue diversity:** Although the 13-concert corpus spans 7 genres and 3 languages (English, Spanish, Turkish), only one show (Zurich Hallenstadion) is a direct smartphone-in-the-crowd arena recording; the remaining 12 are concert broadcast/soundboard/fan recordings with cleaner frequency balance. Expanding crowd-phone recordings across diverse venues (clubs, outdoor stadiums, acoustic halls) is an important next step.
- **Shazam protocol asymmetry:** As noted in Section 3, Shazam searches millions of tracks with no artist prior, whereas our tracker searches 10–18 tracks per artist; additionally, `shazam_compare.py` ran 100 sampled windows per show with single-step baseline gating (`≥ 0.25`) while the full 13-concert ablation used the stricter full-show phone replay harness. Both protocols are reported explicitly so readers can compare on exact terms.
- **Extreme structural rearrangements:** Acoustic/unplugged rearrangements or live intros extending >30 s before matching any studio passage delay initial lock-on until recognizable harmonic/vocal structure enters the 10 s window.
- **Open-source package status:** The Python package in this repository (`live-song-tracker`) ships the standalone PyTorch `PupuM2D-Large` reference pipeline and evidence tracker under the MIT license; the distilled CoreML weights (`LivePupuSmall`, `LivePupuTiny`) and mobile Swift runtime were benchmarked separately on Apple silicon hardware.

---

## 8. Conclusion

Bridging the gap between research-grade music representation models and continuous, battery-safe live concert tracking required coordinated improvements across every layer of the stack. Standard acoustic fingerprinting (Shazam) collapses to **11.3%** recognition (**5.0%** on unseen artists) under live concert distortion. By combining **per-window z-score normalization**, **zero-training per-artist PCA whitening (`64×` smaller libraries)**, **studio-only synthetic concert-hall distillation (`LivePupuSmall`, `12.6×` smaller, `7.45×` faster, +9.8 pts above its own teacher)**, **LLM-guided code evolution via OpenEvolve (`100%` song follow rate, `−32%` wrong lyrics)**, and **adaptive `3.0 s → 12 s` inference scheduling (`~0.8%` ANE duty cycle)**, we demonstrate that sub-second live concert-to-studio alignment is practical, commercially clean (MIT), and thermally effortless on consumer mobile devices.

---

## References

1. **Wang, A. (2003).** *An Industrial Strength Audio Search Algorithm.* Proceedings of the 4th International Conference on Music Information Retrieval (ISMIR 2003).
2. **Gu, Y., et al. (2026).** *Frequency-Aware Self-Supervised Music Representation Learning (PupuM2D).* [arXiv:2606.25713](https://arxiv.org/abs/2606.25713) · Code & Weights (MIT): [github.com/sizigi/PupuM2D](https://github.com/sizigi/PupuM2D).
3. **Mu, J., & Viswanath, P. (2018).** *All-but-the-Top: Simple and Effective Postprocessing for Word Representations.* International Conference on Learning Representations (ICLR 2018).
4. **Novikov, A., et al. (2025).** *AlphaEvolve: A coding agent for scientific and algorithmic discovery.* Google DeepMind Technical Report; open-source evolutionary framework: **OpenEvolve 0.4.1**.
