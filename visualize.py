import torch
from torchinfo import summary
from torchviz import make_dot
from torch.utils.tensorboard import SummaryWriter
import matplotlib.pyplot as plt
import numpy as np

from model import WSR_MGAN_Generator, MetricDiscriminator

def plot_spectrogram(waveform, title="Spectrogram"):
    # Generate a mel-spectrogram using matplotlib
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.specgram(waveform.squeeze().numpy(), Fs=16000, NFFT=512, noverlap=256, cmap='viridis')
    ax.set_title(title)
    ax.set_ylabel('Frequency')
    ax.set_xlabel('Time')
    fig.tight_layout()
    return fig

def main():
    print("Initializing Lite Generator Model...")
    model = WSR_MGAN_Generator(config="lite")
    
    # 1. Print parameter counts using torchinfo
    print("\n--- Model Summary (Generator) ---")
    summary(model, input_size=(1, 1, 16384))
    
    disc = MetricDiscriminator()
    print("\n--- Model Summary (Discriminator) ---")
    summary(disc, input_data=(torch.randn(1, 1, 16384), torch.randn(1, 1, 16384)))

    # 2. Export Computational Graph using torchviz
    print("\nExporting Computational Graph using torchviz...")
    dummy_input = torch.randn(1, 1, 16384)
    y = model(dummy_input)
    dot = make_dot(y, params=dict(model.named_parameters()))
    dot.format = 'png'
    
    import os
    os.makedirs("graphs", exist_ok=True)
    
    try:
        dot.render("graphs/wsr_mgan_generator_graph")
        print("Graph exported as graphs/wsr_mgan_generator_graph.png")
    except Exception as e:
        print(f"Failed to export graph (is graphviz installed?): {e}")

    # 3. Export to TensorBoard
    print("\nExporting dummy data to TensorBoard...")
    writer = SummaryWriter('runs/wsr_mgan_experiment')
    
    # Export graph to tensorboard
    writer.add_graph(model, dummy_input)
    
    # Create some dummy "noisy" and "enhanced" audio
    t = torch.linspace(0, 1, 16000)
    # A simple 440 Hz sine wave as "clean"
    clean_audio = torch.sin(2 * torch.pi * 440 * t).view(1, 1, 16000)
    # Add noise
    noisy_audio = clean_audio + 0.5 * torch.randn(1, 1, 16000)
    
    # Add audio to tensorboard
    writer.add_audio('Audio/Noisy', noisy_audio.squeeze(), 0, sample_rate=16000)
    writer.add_audio('Audio/Clean', clean_audio.squeeze(), 0, sample_rate=16000)
    
    # Add spectrograms to tensorboard
    fig_noisy = plot_spectrogram(noisy_audio, title="Noisy Spectrogram")
    fig_clean = plot_spectrogram(clean_audio, title="Clean Spectrogram")
    
    writer.add_figure('Spectrogram/Noisy', fig_noisy, 0)
    writer.add_figure('Spectrogram/Clean', fig_clean, 0)
    
    writer.close()
    print("TensorBoard export complete. Run `tensorboard --logdir=runs` to view.")

if __name__ == "__main__":
    main()
