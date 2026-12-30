# DeepCutQC

Deep learning quality control for laser microdissection (LMD) microscopy images.

DeepCutQC classifies LMD screencast / microscopy images as **Good Cut** vs **Bad Cut** and supports real-time monitoring during acquisition. The project combines base CNN classifiers, metadata-driven hypernetworks, Grad-CAM explainability, and a PyQt6 desktop UI for live inference.

Developed during Majid Tavakoli's Medical Bioinformatics master's thesis at the University of Verona and research internship at the CECAD Imaging Facility, University of Cologne.

## Highlights

- Binary Good Cut / Bad Cut classification for laser microdissection quality control
- Base networks: EfficientNet-B7, MobileNetV3, ResNet50
- Metadata-driven hypernetworks conditioned on experimental parameters such as laser power, speed, magnification, and aperture
- Grad-CAM visual explanations in the UI
- PyQt6 desktop application for live monitoring and inference
- Preprocessing pipeline for screencast frame extraction, ROI cropping, augmentation, metadata creation, and dataset splitting

## Results

Thesis evaluation highlights:

| Model | Test accuracy | F1 |
|---|---:|---:|
| EfficientNet-B7 | 95.4% | 0.966 |
| MobileNetV3 Large | 94.8% | 0.961 |
| ResNet50 | 87.0% | 0.906 |

Confusion matrices from base-network evaluation are included in `scripts/Base_Network/Evaluation/Result/`.

> Note: hypernetwork results on smaller metadata subsets should be interpreted carefully and are described in detail in the thesis.

## Repository structure

```text
.
├── scripts/
│   ├── Base_Network/
│   │   ├── Training/          # EfficientNet-B7, MobileNetV3-Small, ResNet50 training
│   │   └── Evaluation/        # Evaluation scripts and confusion matrices
│   ├── Hyper_Networks/
│   │   └── Training/          # Hypernetwork training, including 5-fold variant
│   └── Preprocessing/
│       ├── Base_Only/         # Augmentation and dataset splitting for base networks
│       ├── Common/            # Screencast extraction and ROI cropping
│       └── Hyper_Only/        # Metadata creation, augmentation, JSON path repair, splitting
└── UI/
    ├── assets/                # Icons and styles
    ├── configs/models/        # YAML model configs
    ├── core/                  # Inference worker, model manager, Grad-CAM, ROI utilities
    ├── custom_models.py       # Custom PyTorch model wrappers
    ├── main.py                # Desktop UI entry point
    └── requirements.txt       # UI dependencies
```

## Models and data

The `Models/` directory is a placeholder only. Trained weights are approximately **2.6 GB** and are not hosted directly in this GitHub repository. They should be hosted externally, for example on Zenodo or Hugging Face Hub, and linked here when public release permission is confirmed.

Raw LMD data are not included in this repository.

## Running the UI

```bash
cd UI
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python main.py
```

Model weights and local config paths must be configured before live inference.

## Training and evaluation

Training and evaluation scripts are organised by model family under `scripts/`. Before running them, update dataset and output paths for your local environment. Do not commit raw data, trained weights, local virtual environments, or machine-specific paths.

## Thesis

**Deep Learning-Based Real-Time Quality Control for Laser Microdissection Using Metadata-Driven Hypernetworks**

Medical Bioinformatics, University of Verona. Research internship at CECAD Imaging Facility, University of Cologne.

## Contact

Majid Tavakoli — https://github.com/TavakoliMajid

## License

GPL-3.0. See `LICENSE`.

> Public release note: confirm institutional permission before publishing code, figures, model weights, or data derived from CECAD work.
