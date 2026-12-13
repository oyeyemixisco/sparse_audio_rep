# Sparse Representation Learning for Audio Classification and Model Interpretability

This project investigates how sparse autoencoders affect acoustic representations, reconstruction fidelity and downstream environmental sound classification.

## Methodology

- Resample audio to 16 kHz and extract 40-bin log-Mel spectrograms using the short-time Fourier transform (STFT).
- Train two frame-level autoencoders with identical architectures (64 ReLU latent units), adding an L1 activation penalty to the sparse model.
- Aggregate frame representations using mean and standard deviation pooling and train a logistic regression classifier.
- Compare against a log-Mel feature baseline using classification accuracy, macro F1, reconstruction MSE and latent activation sparsity.

Feature standardisation and model fitting use training recordings only.

## Dataset

A balanced subset of [ESC-50](https://github.com/karolpiczak/ESC-50) containing 200 real audio recordings from the 10 ESC-10 categories: chainsaw, clock tick, crackling fire, crying baby, dog, helicopter, rain, rooster, sea waves and sneezing.

- Training: 160 recordings (folds 1–4)
- Testing: 40 recordings (fold 5)
- Epochs: 12
- Random seed: 42
- L1 penalty: 0.15

## Results

| Metric | Log-Mel baseline | Standard AE | Sparse AE |
|---|---:|---:|---:|
| Classification accuracy | 82.50% | 75.00% | 75.00% |
| Macro F1 | 81.69% | 74.09% | 74.11% |
| Reconstruction MSE | — | 0.00304 | 0.01096 |
| Inactive activation fraction | — | 26.34% | 61.80% |
| Mean absolute activation | — | 0.55214 | 0.08221 |

Sparse regularisation increased the fraction of inactive latent activations by 35.46 percentage points while maintaining 75% classification accuracy relative to the standard autoencoder. Reconstruction error increased, and the log-Mel baseline achieved the highest classification accuracy.

![Experimental comparison](results/esc50/comparison.png)

### Latent activation analysis

![Latent activations and spectrogram reconstructions](results/esc50/activations.png)

The heatmaps illustrate more selective activation patterns for the sparse model on an example test recording. Reconstruction MSE is measured in standardised feature space; an activation is considered inactive at or below 1e-6.

[Full experimental metrics](results/esc50/metrics.json)

## Installation and usage

Python 3.11 is recommended. On Intel macOS, PyTorch 2.2.2 can be used if newer wheels are unavailable.

```bash
python -m pip install -r requirements.txt
```

Prepare the ESC-50 subset using `download_esc50_subset.py` (if included in your checkout), or download the dataset manually. The subset contains four recordings per category per official fold, with corresponding metadata in `data/ESC-50/meta/esc50.csv` and audio files in `data/ESC-50/audio/`.

```bash
python download_esc50_subset.py
python experiment.py --esc50 data/ESC-50 --out results/esc50 --epochs 12 --seed 42 --penalty 0.15 --test-fold 5
python -m pytest -q
```

An optional offline synthetic benchmark is available with `python experiment.py`. Raw audio and model weights are excluded from Git.

## Limitations

The evaluation uses a small subset and one held-out fold; results are not a full ESC-50 benchmark. Sparse activations do not establish semantic interpretability without further analysis. The models operate on individual frames rather than temporal sequences and do not use pretrained self-supervised audio embeddings. Future work could explore temporal sparse encoders, pretrained embeddings, five-fold evaluation and perceptual listening tests.

## References

- Piczak, K. J. (2015). ESC: Dataset for Environmental Sound Classification. ACM Multimedia.
- [Official ESC-50 repository](https://github.com/karolpiczak/ESC-50)

AI-assisted starter code was used in developing this prototype.
