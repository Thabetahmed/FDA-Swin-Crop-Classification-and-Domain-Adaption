# Cross-domain crop classification in Algeria

Code for the ASEC 2026 poster [Bridging Cross-Continental Remote Sensing Domain Shifts for Crop Classification via Fourier Spectral Alignment and Swin Transformers](https://sciforum.net/paper/39012).

Labelled crop data is plentiful in Europe and scarce in Algeria. This project transfers a cereal classifier from French Sentinel-2 imagery (PASTIS) to Algerian fields, where only 196 labelled samples were available for training and validation.

## Results

Cereal against non-cereal, on a validation set kept spatially separate from the training data, as published at ASEC 2026:

| Method | Macro-F1 |
|---|---|
| Deep CORAL | 75.4% |
| DANN | 78.2% |
| **Fourier adaptation + mixed batches (ours)** | **93.2% ± 1.2%** |

What each part adds:

| Training data | F1 |
|---|---|
| European images only, no adaptation | 58.7% |
| Mixed batches, without Fourier adaptation | 88.3% |
| Mixed batches, with Fourier adaptation | 93.2% |

**About the notebooks.** They come from the February 2026 version of the experiment, which used 193 Algerian patches (101 for training, 92 for validation). Their saved outputs therefore differ from the published figures, and they do not include the Deep CORAL and DANN baselines.

## Method

1. **Max-NDVI compositing.** Each PASTIS time series (January to April) is reduced to one 10-band image by keeping every pixel at its highest NDVI. This reduces the effect of different growing calendars.
2. **Fourier domain adaptation.** The low-frequency amplitudes of each European image are replaced with those of an Algerian training image. The phase, which holds field boundaries, is kept.
3. **Mixed-batch training.** A Swin-Tiny model pre-trained on ImageNet, adapted to 10 input bands, is fine-tuned on batches of 50% adapted European and 50% real Algerian images.

Settings used in the notebooks: AdamW, learning rate 1e-5, weight decay 0.01, batch size 16, β = 0.01 for the Fourier window.

## Notebooks

Run them in this order:

| Notebook | Purpose |
|---|---|
| `data_extraction.ipynb` | Extract Algerian Sentinel-2 patches from Google Earth Engine |
| `pastis_transformation.ipynb` | Build the Max-NDVI composites from PASTIS |
| `fda.ipynb` | Apply the Fourier adaptation |
| `swin.ipynb` | Train the classifier |
| `swin copy.ipynb` | The same training, repeated with five random seeds |
| `inference.ipynb` | Evaluate on the Algerian validation set |

`approach2.ipynb` and `approach3.ipynb` hold the comparisons without Fourier adaptation and with standard transfer learning. The other notebooks are early experiments and tests on other data. `main.tex` is an early draft of the paper; the ASEC 2026 version replaces it.

## Setup

```bash
git clone https://github.com/Thabetahmed/FDA-Swin-Crop-Classification-and-Domain-Adaption.git
cd FDA-Swin-Crop-Classification-and-Domain-Adaption
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

You also need the [PASTIS dataset](https://github.com/VSainteuf/pastis-benchmark) and a Google Earth Engine account. The Algerian field data and the trained weights are not included. The notebooks use absolute paths (`/home/crop/Desktop/...`), so change them to your own folders first.

## Citation

```bibtex
@inproceedings{thebatmazouz2026bridging,
  title     = {Bridging Cross-Continental Remote Sensing Domain Shifts for Crop Classification via Fourier Spectral Alignment and Swin Transformers},
  author    = {Thebat Mazouz, Ahmed and Sekhsoukh, Hachem Safi Eddine and Guergour, Youcef and Iftene, Meziane and Larabi, Mohammed El Amin},
  booktitle = {Proceedings of the 7th International Electronic Conference on Applied Sciences (ASEC 2026)},
  publisher = {MDPI},
  year      = {2026},
  url       = {https://sciforum.net/paper/39012}
}
```

## Acknowledgments

- The Algerian Space Agency (ASAL), for the ground-truth data and its collaboration
- [PASTIS](https://github.com/VSainteuf/pastis-benchmark), Garnot and Landrieu, 2021
- [Swin Transformer](https://github.com/microsoft/Swin-Transformer), Liu et al., 2021
- [FDA](https://github.com/YanchaoYang/FDA), Yang and Soatto, 2020

Released under the MIT License.

Contact: Ahmed Thebat Mazouz, ahmed.mazouz@ensia.edu.dz
