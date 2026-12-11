# AneuDSAPilot

AneuDSAPilot is a research workflow for intracranial aneurysm segmentation and embolization-device planning from rotational digital subtraction angiography (DSA). It combines MambaClinix segmentation, ROI-based radiomics, and separate models for stent-use recommendation and framing-coil diameter prediction.

**Research use only. Not for clinical decision-making.**
## Software demonstration

[![AneuDSAPilot demonstration](Video/AneuDSAPilot_cover.jpg)](Video/AneuDSAPilot.mp4)

[Watch the full software demonstration](Video/AneuDSAPilot.mp4)
## Repository layout

| Directory | Contents |
| --- | --- |
| `desktop/` | React, TypeScript, and Electron interface |
| `backend/` | Python workers for segmentation, preview, ROI export, feature extraction, and prediction |
| `Segmentation/` | MambaClinix and nnU-Net-derived segmentation source |
| `Shared_ROI_Radiomics/` | ROI derivation, radiomics, MICD, and Z-score utilities |
| `Neutoform_Atlas/` | Stent-use model development and evaluation scripts |
| `Framing_coil_diameter/` | Framing-coil model development and evaluation scripts |
| `docs/` | [Live segmentation notes](docs/LIVE_SEGMENTATION.md) and [changelog](docs/CHANGELOG.md) |

## Python dependencies

Use a dedicated Python environment. The core numerical dependencies are listed in [requirements.txt](requirements.txt); they reflect the Windows research environment rather than a complete environment lock.

```powershell
python -m pip install -r requirements.txt
```

The Windows desktop launcher expects a Conda environment named `lasso`. Live segmentation needs a CUDA-enabled PyTorch build compatible with the GPU and driver, the original nnU-Net plans and dataset configuration, and a compatible nnU-Net dependency environment. The tested build used Python 3.9.25 and PyTorch 2.8.0 with CUDA 12.9. See [live segmentation](docs/LIVE_SEGMENTATION.md) for the Windows-specific setup. The segmentation package separately declares its dependencies in [Segmentation/setup.py](Segmentation/setup.py). Install any platform-specific PyTorch or Mamba dependencies for the selected platform separately.

## Windows desktop build

With Node.js and npm installed, run:

```powershell
cd desktop
npm ci
npx --no install-electron
npm run build
npm start
```

This builds the interface from source. The original Windows shortcut is not included. Before running inference, configure the environment variables below. Default paths are relative to this repository. Building the interface does not install models or datasets.

| Environment variable | Purpose and default |
| --- | --- |
| `ANEUDSAPILOT_RESEARCH_ROOT` | External feature sources, fixed training statistics, and downstream model directories. Default: `data/research/`. |
| `ANEUDSAPILOT_DSA_DIR` | Desktop input browse directory. Default: `data/3D_images/`. |
| `ANEUDSAPILOT_OUTPUT_DIR` | Desktop ROI output directory. Default: `outputs/live_segmentation/`. |
| `ANEUDSAPILOT_SEGMENTATION_ROOT` | External segmentation artifact root. Default: `data/segmentation/`. |
| `ANEUDSAPILOT_SEGMENTATION_MODEL_DIR` | Optional direct path to the trained model configuration directory. |
| `ANEUDSAPILOT_SEGMENTATION_SOURCE` | Optional alternate source tree containing `nnunetv2/`. The bundled source is used unless an original local fork is present under the configured artifact root. |
| `ANEUDSAPILOT_ZSCORE_TRAIN_DIR` | Optional training-table directory for the standalone Z-score script. |

Standalone nnU-Net training and preprocessing also honor `nnUNet_raw`, `nnUNet_preprocessed`, and `nnUNet_results`. Optional upstream examples require locally configured inputs. The LSF examples use `NNUNET_LSF_ENV_SCRIPT` and `NNUNET_LSF_SOURCE_DIR`.

## Workflow and reproducibility

1. Load a preprocessed DSA projection series in NIfTI format (`.nii.gz`).
2. Run segmentation and derive WholeROI, MaxROI, PeriWholeROI-3, and PeriMaxROI-3. The perianeurysmal masks distinguish the original ROI from the added three-pixel ring.
3. Extract the selected radiomics features and measure the maximum inscribed circle diameter (MICD) on the MaxROI mask in pixels. Apply the fixed training Z-score parameters.
4. Run the stent and framing-coil models and review the two outputs.

This source distribution does not include trained model artifacts, patient images or masks, cohort-level feature tables, training normalization tables, or prediction files. Running the exact frozen models requires authorized access to those external artifacts and the recorded training settings. 

## License

See [LICENSE](LICENSE) for the scope of the rights notice and [Segmentation/LICENSE](Segmentation/LICENSE) for the upstream Apache License 2.0.

See [third-party source modifications](Segmentation/MODIFICATIONS.md) for the per-file notice inventory.
