import torch
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from model import WSR_MGAN_Generator, MetricDiscriminator
from loss import WSR_MGAN_Loss
import argparse
from dataset import AudioDataset
from torch.utils.tensorboard import SummaryWriter

def train(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # 1. Initialize models
    generator = WSR_MGAN_Generator(config="lite").to(device)
    discriminator = MetricDiscriminator().to(device)
    
    # 2. Optimizers
    opt_g = optim.Adam(generator.parameters(), lr=args.lr, betas=(0.9, 0.999))
    opt_d = optim.Adam(discriminator.parameters(), lr=args.lr, betas=(0.9, 0.999))
    
    # 3. Loss function
    criterion = WSR_MGAN_Loss(alpha1=1.0, alpha2=1.0, alpha3=1.0).to(device)
    
    # 4. Dataset and DataLoader
    clean_dir = "data/clean"
    noisy_dir = "data/noisy"
    dataset = AudioDataset(clean_dir, noisy_dir)
    dataloader = DataLoader(dataset, batch_size=4, shuffle=True)
    
    print("Starting training loop with actual dataset...")
    
    writer = SummaryWriter(log_dir="runs/wsrmgan_experiment")
    global_step = 0
    
    for epoch in range(args.epochs):
        generator.train()
        discriminator.train()
        
        for batch_idx, (clean, noisy) in enumerate(dataloader):
            clean = clean.to(device)
            noisy = noisy.to(device)
            
            # --- Train Discriminator ---
            opt_d.zero_grad()
            
            # Generator forward pass
            enhanced = generator(noisy)
            
            # Discriminator forward passes
            d_real = discriminator(clean, clean)
            d_fake = discriminator(clean, enhanced.detach())
            
            # We assume PESQ score is randomly generated here between 0 and 1 since we don't have the real PESQ function yet
            pesq_fake = torch.rand(clean.size(0), 1).to(device)
            
            # Mixup
            alpha = torch.distributions.Beta(0.5, 0.5).sample().item()
            mix = alpha * clean + (1 - alpha) * enhanced.detach()
            d_mix = discriminator(clean, mix)
            pesq_mix = torch.rand(clean.size(0), 1).to(device) # dummy PESQ
            
            loss_d, loss_real, loss_fake, loss_mix = criterion.discriminator_loss(d_real, d_fake, pesq_fake, d_mix, pesq_mix)
            loss_d.backward()
            opt_d.step()
            
            # --- Train Generator ---
            opt_g.zero_grad()
            
            # Discriminator evaluate generated sample
            d_fake_for_g = discriminator(clean, enhanced)
            
            loss_g, l1, stft, adv = criterion.generator_loss(clean, enhanced, d_fake_for_g)
            loss_g.backward()
            opt_g.step()
            
            print(f"Epoch [{epoch+1}/{args.epochs}] Batch {batch_idx+1}/{len(dataloader)}")
            print(f"  D Loss: {loss_d.item():.4f} (Real: {loss_real.item():.4f}, Fake: {loss_fake.item():.4f}, Mix: {loss_mix.item():.4f})")
            print(f"  G Loss: {loss_g.item():.4f} (L1: {l1.item():.4f}, STFT: {stft.item():.4f}, Adv: {adv.item():.4f})")
            
            # Log to TensorBoard
            writer.add_scalar('Loss/Discriminator/Total', loss_d.item(), global_step)
            writer.add_scalar('Loss/Discriminator/Real', loss_real.item(), global_step)
            writer.add_scalar('Loss/Discriminator/Fake', loss_fake.item(), global_step)
            writer.add_scalar('Loss/Discriminator/Mix', loss_mix.item(), global_step)
            
            writer.add_scalar('Loss/Generator/Total', loss_g.item(), global_step)
            writer.add_scalar('Loss/Generator/L1', l1.item(), global_step)
            writer.add_scalar('Loss/Generator/STFT', stft.item(), global_step)
            writer.add_scalar('Loss/Generator/Adv', adv.item(), global_step)
            
            global_step += 1
            
    writer.close()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--lr", type=float, default=2e-4)
    args = parser.parse_args()
    train(args)
