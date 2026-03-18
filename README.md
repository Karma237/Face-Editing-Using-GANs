# Face Editing using GANs

## Overview

This project performs semantic face editing using pretrained GAN models. The goal of this repository is to wrap existing GAN-based methods (HyperStyle, InterFaceGAN, StyleCLIP) into a unified pipeline and add features such as controlled editing modes, multi-edit support, and a CLI.

Given an input face image, the system applies:

- Hair editing (style and color)
- Age transformation
- Facial expression editing (smile)
- Head pose manipulation

All edits are performed using pretrained GAN models without additional training, relying on latent-space manipulation.

---

## Method (High-Level)

The pipeline combines three main components:

- **HyperStyle**: encodes real images into StyleGAN latent space
- **InterFaceGAN**: controls age, smile, and pose using latent directions
- **StyleCLIP**: performs hair edits using text prompts

Pipeline idea:

```text
image → latent → modify → reconstruct
```

This approach leverages the semantic structure of the StyleGAN latent space, where directions correspond to interpretable attributes such as age, expression, and pose.

---

## Editing Modes

Example outputs for each mode are shown below.

### 1. Basic (bidirectional sweep)

Sweeps the full factor range in both directions (for example, `-5` to `+5`). Produces multiple outputs per image showing the continuum.

| Sample 1                                                             | Sample 2                                                             |
| -------------------------------------------------------------------- | -------------------------------------------------------------------- |
| ![age sweep 1](data/output/edits/age/editing_results/age/face_1.png) | ![age sweep 2](data/output/edits/age/editing_results/age/face_2.png) |

```bash
python scripts/run_pipeline.py --input data/input --edits age smile pose
```

### 2. Controlled target

Runs a single direction per edit: `older`, `younger`, `smile`, `less_smile`, `left`, `right`, or hair targets such as `blonde` and `red`.

| `age_older`                                               | `expression_smile`                                           |
| --------------------------------------------------------- | ------------------------------------------------------------ |
| ![age older](data/output/controlled/age_older/face_1.png) | ![smile](data/output/controlled/expression_smile/face_1.png) |

```bash
python scripts/run_pipeline.py --input data/input --edits age smile --controlled --age-target older --smile-target smile
```

### 3. Controlled factor

Strength controls the magnitude of the edit. For example, `--age-strength 3` gives a moderate edit, while `--age-strength 5` gives a stronger effect.

| older (strength 3)                                        | younger (strength 3)                                          |
| --------------------------------------------------------- | ------------------------------------------------------------- |
| ![age older](data/output/controlled/age_older/face_1.png) | ![age younger](data/output/controlled/age_younger/face_1.png) |

Varying `--age-strength` (for example `2`, `3`, `5`) changes the effect magnitude.

```bash
# Subtle (strength 2)
python scripts/run_pipeline.py --input data/input --edits age --controlled --age-target older --age-strength 2

# Strong (strength 5)
python scripts/run_pipeline.py --input data/input --edits age --controlled --age-target older --age-strength 5
```

### 4. Multi-edit

Combines age, smile, and pose in one run. Produces coupled outputs for each sample.

| Sample 1                                                            | Sample 2                                                            |
| ------------------------------------------------------------------- | ------------------------------------------------------------------- |
| ![multi 1](data/output/edits/multi_edit/editing_coupled/face_1.png) | ![multi 2](data/output/edits/multi_edit/editing_coupled/face_2.png) |

```bash
python scripts/run_pipeline.py --input data/input --edits age smile pose
```

Requires `age`, `smile`, and `pose` in `--edits`, and uses `--multi-edit-samples` to control the number of processed images.

---

## Project Structure

```text
Face-Editing-Using-GANs/
│
├── data/
│   ├── input/                 # input images
│   └── output/                # outputs (edits/, controlled/, hair_base/)
│
├── scripts/
│   ├── run_pipeline.py        # main CLI
│   ├── helpers.py
│   ├── download_models.py     # download pretrained weights
│   └── test_run_pipeline.py
│
├── external/
│   └── hyperstyle/            # HyperStyle repo (clone + apply CHANGES.md)
│
├── report.ipynb               # project report
├── requirements.txt
├── Dockerfile                 # GPU container build
├── CHANGES.md                 # detailed changes and fixes
└── README.md
```

---

## Setup (Reproducibility)

### Option A: Build container (Docker)

Ensure `external/hyperstyle` is present before building.

```bash
# Build (requires Docker with GPU support)
docker build -t face-editing-gans .

# Run pipeline (mount data, use GPU)
docker run --gpus all -v $(pwd)/data:/app/data face-editing-gans \
  python scripts/run_pipeline.py --input data/input --edits age --n-images 1

# Interactive shell
docker run --gpus all -it -v $(pwd)/data:/app/data face-editing-gans bash
```

Inside the container, run the following once:

```bash
python scripts/download_models.py
```

Then use `run_pipeline.py` normally. Mounting `data/` ensures inputs and outputs persist outside the container.

### Option B: Local setup

#### 1. Clone project

```bash
git clone https://github.com/Karma237/Face-Editing-Using-GANs
cd Face-Editing-Using-GANs
```

#### 2. Ensure HyperStyle is present

Clone HyperStyle and apply the modifications documented in `CHANGES.md`:

```bash
git clone https://github.com/yuval-alaluf/hyperstyle external/hyperstyle
# Apply changes from CHANGES.md (--factor, factor/factor_range branch, latent shape fix, etc.)
```

#### 3. Install dependencies

```bash
pip install -r requirements.txt
```

PyTorch with CUDA is recommended and may need to be installed separately depending on your system.

#### 4. Download pretrained models

```bash
python scripts/download_models.py
```

| Argument    | Description                                              |
| ----------- | -------------------------------------------------------- |
| `--minimal` | Only download HyperStyle and W-encoder weights           |
| `--verify`  | Verify that each checkpoint loads correctly with PyTorch |

Models are placed in `external/hyperstyle/pretrained_models/`:

* `hyperstyle_ffhq.pt`
* `faces_w_encoder.pt`
* `stylegan2-ffhq-config-f.pt`

#### 5. Add input images

Place aligned face images in `data/input/`.

---

## Usage

### CLI Reference

| Argument                       | Type | Default               | Description                                                                     |
| ------------------------------ | ---- | --------------------- | ------------------------------------------------------------------------------- |
| `--input`                      | str  | `None`                | Input image directory. If omitted, uses `data/input` or `data/input/input`.     |
| `--edits`                      | list | `age smile pose hair` | Edits to run. Choices: `age`, `smile`, `pose`, `hair`.                          |
| `--controlled`                 | flag | `False`               | Enable single-factor controlled mode.                                           |
| `--run-all-controlled-targets` | flag | `False`               | Run all targets for each edit.                                                  |
| `--age-target`                 | str  | `older`               | Age direction in controlled mode. Choices: `older`, `younger`.                  |
| `--smile-target`               | str  | `smile`               | Expression direction in controlled mode. Choices: `smile`, `less_smile`.          |
| `--pose-target`                | str  | `right`               | Pose direction in controlled mode. Choices: `left`, `right`.                    |
| `--hair-target`                | str  | `None`                | Single hair edit in controlled mode. If omitted, runs all supported hair edits. |
| `--age-strength`               | int  | `3`                   | Age edit strength (must be greater than `0`).                                   |
| `--smile-strength`             | int  | `3`                   | Smile edit strength (must be greater than `0`).                                |
| `--pose-strength`              | int  | `3`                   | Pose edit strength (must be greater than `0`).                                  |
| `--n-images`                   | int  | `None`                | Number of images to process. If omitted, all images are processed.              |
| `--multi-edit-samples`         | int  | `2`                   | Number of images used for multi-edit mode.                                      |

### Examples

```bash
# Basic sweep
python scripts/run_pipeline.py --input data/input --edits age smile pose hair

# Controlled
python scripts/run_pipeline.py --input data/input --edits age pose --controlled --age-target older --pose-target left

# All controlled targets
python scripts/run_pipeline.py --input data/input --edits age smile --controlled --run-all-controlled-targets

# Limit images
python scripts/run_pipeline.py --input data/input --edits age --n-images 2

# Single hair target
python scripts/run_pipeline.py --input data/input --edits hair --hair-target blonde
```

---

## Outputs

Results are saved in `data/output/`:

```text
data/output/
├── edits/           # sweep mode (age/, smile/, pose/, multi_edit/)
├── controlled/      # single-factor mode (age_older/, expression_smile/, hair_blonde/, etc.)
└── hair_base/       # StyleCLIP hair outputs
```

---

## Modifications to External Code (HyperStyle)

To support controlled editing and improve stability, the following changes were made to the HyperStyle codebase:

1. **`options/test_options.py`**: added a `--factor` argument for controlled edits
2. **`editing/inference_face_editing.py`**: switched between factor range (sweep) and single factor (controlled)
3. **`editing/face_editor.py`**: fixed a latent shape bug that caused GPU out-of-memory errors in controlled mode

Detailed changes are documented in `CHANGES.md`.

---

## Notes

* No training is performed
* All edits are done via latent space manipulation
* The focus is on controllable semantic editing of real face images

---

## Limitations

* Extreme edits may distort identity
* Hair editing is less stable than other edits
* The pipeline works best on aligned face images

---

## Reproducibility

To reproduce results:

1. Clone the repository
2. Run `python scripts/download_models.py`
3. Place images in `data/input/`
4. Run the pipeline

---

## Project Focus

This project focuses on controllable semantic manipulation of real face images using pretrained GAN models. The repository wraps HyperStyle, InterFaceGAN, and StyleCLIP into a single pipeline and extends them with features such as controlled target and factor modes, multi-edit support, and bidirectional sweeps.

Rather than training a model from scratch, the work emphasizes:

* understanding latent space representations
* applying interpretable directions for editing
* integrating multiple GAN-based methods into a unified pipeline

---

## Acknowledgements

* [HyperStyle](https://github.com/yuval-alaluf/hyperstyle)
* [InterFaceGAN](https://github.com/genforce/interfacegan)
* [StyleCLIP](https://github.com/orpatashnik/StyleCLIP)
* [StyleGAN2](https://github.com/NVlabs/stylegan2)
