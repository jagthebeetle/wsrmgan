import os
import torch
import torchaudio
import random
import math

def generate_white_noise(length):
    return torch.randn(length)

def generate_pink_noise(length):
    # Generating pink noise by filtering white noise
    white = torch.randn(length)
    # Simple 1/f filter approximation
    pink = torch.zeros(length)
    b0 = b1 = b2 = b3 = b4 = b5 = b6 = 0.0
    for i in range(length):
        w = white[i].item()
        b0 = 0.99886 * b0 + w * 0.0555179
        b1 = 0.99332 * b1 + w * 0.0750759
        b2 = 0.96900 * b2 + w * 0.1538520
        b3 = 0.86650 * b3 + w * 0.3104856
        b4 = 0.55000 * b4 + w * 0.5329522
        b5 = -0.7616 * b5 - w * 0.0168980
        pink[i] = b0 + b1 + b2 + b3 + b4 + b5 + b6 + w * 0.5362
        b6 = w * 0.115926
    # Normalize
    pink = pink / torch.max(torch.abs(pink))
    return pink

def add_noise(clean_waveform, noise_waveform, snr_db):
    """
    Mix clean and noise waveforms at a specific SNR level.
    """
    clean_power = torch.mean(clean_waveform ** 2)
    noise_power = torch.mean(noise_waveform ** 2)
    
    if noise_power == 0:
        return clean_waveform
        
    # Desired noise power based on SNR
    target_noise_power = clean_power / (10 ** (snr_db / 10))
    
    # Scale noise
    scaling_factor = torch.sqrt(target_noise_power / noise_power)
    scaled_noise = noise_waveform * scaling_factor
    
    return clean_waveform + scaled_noise

def main():
    os.makedirs('data/clean', exist_ok=True)
    os.makedirs('data/noisy', exist_ok=True)
    
    print("Downloading torchaudio YESNO dataset as source for clean speech...")
    dataset = torchaudio.datasets.YESNO('./downloads', download=True)
    
    target_sr = 16000
    chunk_length = 16384 # 16384 samples is ~1 second at 16kHz
    num_samples = 100
    
    samples_generated = 0
    
    print(f"Generating {num_samples} noisy/clean pairs...")
    
    while samples_generated < num_samples:
        # Pick a random clean speech file
        idx = random.randint(0, len(dataset) - 1)
        waveform, sample_rate, _ = dataset[idx]
        
        # Resample if needed
        if sample_rate != target_sr:
            resampler = torchaudio.transforms.Resample(sample_rate, target_sr)
            waveform = resampler(waveform)
            
        # Ensure it's long enough
        if waveform.shape[1] < chunk_length:
            # Pad
            padding = chunk_length - waveform.shape[1]
            waveform = torch.nn.functional.pad(waveform, (0, padding))
            
        # Extract a random chunk
        start = random.randint(0, waveform.shape[1] - chunk_length)
        clean_chunk = waveform[:, start:start+chunk_length].squeeze(0)
        
        # Generate noise
        noise_type = random.choice(['white', 'pink'])
        if noise_type == 'white':
            noise = generate_white_noise(chunk_length)
        else:
            noise = generate_pink_noise(chunk_length)
            
        # Pick SNR level
        snr = random.choice([-5, 0, 5, 10, 15, 20])
        
        # Mix
        noisy_chunk = add_noise(clean_chunk, noise, snr)
        
        # Apply random gain
        gain = random.uniform(0.5, 1.5)
        clean_chunk = clean_chunk * gain
        noisy_chunk = noisy_chunk * gain
        
        # Prevent clipping
        max_val = max(torch.max(torch.abs(clean_chunk)), torch.max(torch.abs(noisy_chunk)))
        if max_val > 0.99:
            clean_chunk = clean_chunk / max_val * 0.99
            noisy_chunk = noisy_chunk / max_val * 0.99
            
        # Save
        clean_path = f"data/clean/sample_{samples_generated}.wav"
        noisy_path = f"data/noisy/sample_{samples_generated}.wav"
        
        torchaudio.save(clean_path, clean_chunk.unsqueeze(0), target_sr)
        torchaudio.save(noisy_path, noisy_chunk.unsqueeze(0), target_sr)
        
        samples_generated += 1
        
    print(f"Successfully generated {num_samples} samples in data/clean and data/noisy")

if __name__ == '__main__':
    main()
