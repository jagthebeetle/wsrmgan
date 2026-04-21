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
├── dataset.py            # Custom AudioDataset for loading generated clean/noisy pairs
├── generate_dataset.py   # Script to synthesize pre-training dataset (noisy/clean pairs)
├── train.py              # Training loop with dynamic TensorBoard logging (metrics, audio)
├── visualize.py          # Offline static analysis (parameter counts, computational graphs)
└── README.md             # Project documentation
```

## Running Validations & Training

You can validate the implementation and explore the architectural footprint using our tools. We maintain a clean separation of concerns: `visualize.py` acts as a static offline analyzer, while `train.py` handles all dynamic metrics and logs.

1. **Static Analysis & Architecture Constraints (`visualize.py`)**
   Run the offline visualization script to verify the model dimensions, print exact parameter counts via `torchinfo` (ensuring we meet the ~1.62M constraint of the lite model), and export static node-edge `.png` graphs of the generator via `torchviz`.
   ```bash
   mamba run -n wsrmgan python visualize.py
   ```

2. **Generate Training Dataset**
   Generate a set of mixed clean/noisy waveforms to use for training tests.
   ```bash
   mamba run -n wsrmgan python generate_dataset.py
   ```

3. **Train Model & TensorBoard Logging (`train.py`)**
   Run the training loop. This script records loss metrics directly to TensorBoard to track model convergence dynamically over time.
   ```bash
   mamba run -n wsrmgan python train.py --epochs 3
   ```

4. **View TensorBoard**
   Start the TensorBoard server to view live training graphs and dynamic logs.
   ```bash
   mamba run -n wsrmgan tensorboard --logdir=runs
   ```

## TODOs

- [ ] **Data Pipeline**: Hook up the downloaded VCTK dataset to a PyTorch `DataLoader` inside `train.py`.
- [ ] **Audiogram Filtering**: Integrate the `data/audiogram.py` filter into the pre-training data preparation pipeline.
- [ ] **PESQ Integration**: Replace the dummy PESQ scores in `train.py` with an actual differentiable (or surrogate) PESQ metric for the Metric Discriminator.
- [ ] **Training Run**: Execute a full training run on the VCTK dataset and save model checkpoints.
