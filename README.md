This repository contains a **minimal reimplementation of Aeroblade**, based on the original work by Jonas Ricker:
[https://github.com/jonasricker/aeroblade](https://github.com/jonasricker/aeroblade)

The goal of this project is to provide a **small, self-contained, and easy-to-read implementation** of Aeroblade-style adversarial attacks against diffusion-based autoencoders (Stable Diffusion v1.5 VAE), focusing on clarity rather than completeness or performance.

---

## What is implemented

* Minimal **FGSM** and **PGD** adversarial attacks
* Target: **Stable Diffusion v1.5 VAE**
* Perturbations constrained in L-infinity norm
* Optional simple **defense / mitigation baseline**
* Lightweight analysis visualizations

This is **not** a full reproduction of the original repository. Many components (training pipelines, extended evaluations, configs) are intentionally omitted.

---

## Project Structure

```
.
├── ai_images/                     # Input images
├── deepfakes_fgsm/                # FGSM adversarial outputs
├── deepfakes_pgd/                 # PGD adversarial outputs
├── aeroblade_min.py               # Minimal Aeroblade implementation
├── aeroblade_min_with_Defense.py  # Minimal Aeroblade + simple defense for FGSM + PGD
├── fgsm&pgd_images_making.py      # FGSM / PGD image generation script
├── aeroblade_analysis.png         # ai_images analysis
├── aeroblade_analysis_fgsm.png    # FGSM analysis
├── aeroblade_analysis_pgd.png     # PGD analysis
├── LICENSE
└── README.md
```
---

## Installation

### Requirements

* Python 3.9+
* PyTorch
* CUDA-capable GPU recommended

### Dependencies

```bash
pip install torch torchvision diffusers lpips pillow tqdm accelerate
```

Ensure your PyTorch installation matches your CUDA version.

---

## Usage

1. Place input images in:

```
ai_images/
```

2. Run adversarial image generation:

```bash
python fgsm&pgd_images_making.py
```

3. Generated outputs will appear in:

* `deepfakes_fgsm/`
* `deepfakes_pgd/`

You can also run the minimal standalone implementations directly:

```bash
python aeroblade_min.py
python aeroblade_min_with_Defense.py
```

---

## Parameters

Key parameters are defined directly in the scripts:

* **FGSM**: `epsilon`
* **PGD**: `epsilon`, `alpha`, `steps`

These control the trade-off between perceptual similarity and attack strength.

---

## Relationship to Original Aeroblade

This repository is a **minimal reimplementation**, not an official fork.

For the full method, experiments, and context, see the original repository:

* Jonas Ricker et al., *Aeroblade*
* [https://github.com/jonasricker/aeroblade](https://github.com/jonasricker/aeroblade)

All credit for the original idea and method goes to the original authors.

---

## Additional References

The implementation of **FGSM / PGD attacks and the defense baseline** is also informed by the following work:

* *Inspector for Face Forgery Detection: Defending Against Adversarial Attacks from Coarse to Fine*

This paper influenced both the **attack formulation** and the **defensive intuition** used in the minimal defense variant.

---

## License

This project is released under the included `LICENSE` file.

---

## Citation

If you use this code in academic work, please cite the original Aeroblade paper and repository, not this minimal reimplementation.
