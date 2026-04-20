# WSR-MGAN PyTorch Implementation

This repository explores the speech enhancement architecture proposed in the paper [Speech enhancement deep-learning architecture for efficient edge processing](https://arxiv.org/abs/2405.16834). 

The goal of this project is to implement the "lite" version of the WSR-MGAN (WaveUNet squeeze-excitation Res2-based metric generative adversarial network) model for time-domain, single-channel speech enhancement.

## Directory Structure

```text
wsrmgan/
├── data/
│   └── audiogram.py      # Data preparation and hearing loss simulation pipelines
├── scripts/
│   └── extract_pdf.py    # Utility script to extract text from PDFs
├── model.py              # WSR-MGAN core architecture (Generator & Discriminator)
├── loss.py               # Multi-Resolution STFT and Adversarial Loss functions
├── train.py              # Training loop skeleton
├── visualize.py          # Script for computational graphs and TensorBoard output
└── README.md             # Project documentation
```

## Running Validations

You can validate the implementation and explore the architectural footprint using our visualization scripts.

1. **Verify Model Dimensions & Parameters**
   Run the model file directly to ensure the output tensor shapes match the input and to print the exact parameter counts (verifying the ~1.62M constraint of the lite model).
   ```bash
   mamba run -n wsrmgan python model.py
   ```

2. **Generate TensorBoard Visualizations**
   Run the visualization script to generate a computational graph and dummy spectrogram outputs.
   ```bash
   mamba run -n wsrmgan python visualize.py
   ```

3. **View TensorBoard**
   Start the TensorBoard server to view the generated graphs, audio clips, and spectrograms.
   ```bash
   mamba run -n wsrmgan tensorboard --logdir=runs
   ```

## TODOs

- [ ] **Data Pipeline**: Hook up the downloaded VCTK dataset to a PyTorch `DataLoader` inside `train.py`.
- [ ] **Audiogram Filtering**: Integrate the `data/audiogram.py` filter into the pre-training data preparation pipeline.
- [ ] **PESQ Integration**: Replace the dummy PESQ scores in `train.py` with an actual differentiable (or surrogate) PESQ metric for the Metric Discriminator.
- [ ] **Training Run**: Execute a full training run on the VCTK dataset and save model checkpoints.
