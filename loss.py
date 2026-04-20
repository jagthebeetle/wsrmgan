import torch
import torch.nn as nn
import torch.nn.functional as F

class STFTLoss(nn.Module):
    def __init__(self, fft_size=1024, shift_size=256, win_length=1024, window="hann_window"):
        super(STFTLoss, self).__init__()
        self.fft_size = fft_size
        self.shift_size = shift_size
        self.win_length = win_length
        self.register_buffer("window", getattr(torch, window)(win_length))

    def forward(self, x, y):
        # x, y: [B, 1, T]
        x_stft = torch.stft(x.squeeze(1), n_fft=self.fft_size, hop_length=self.shift_size, 
                            win_length=self.win_length, window=self.window, return_complex=True)
        y_stft = torch.stft(y.squeeze(1), n_fft=self.fft_size, hop_length=self.shift_size, 
                            win_length=self.win_length, window=self.window, return_complex=True)
        
        x_mag = torch.abs(x_stft) + 1e-7
        y_mag = torch.abs(y_stft) + 1e-7
        
        sc_loss = torch.norm(x_mag - y_mag, p="fro") / torch.norm(x_mag, p="fro")
        mag_loss = F.l1_loss(torch.log(x_mag), torch.log(y_mag))
        
        return sc_loss + mag_loss

class MultiResolutionSTFTLoss(nn.Module):
    def __init__(self, fft_sizes=[512, 1024, 2048], hop_sizes=[128, 256, 512], win_lengths=[512, 1024, 2048]):
        super(MultiResolutionSTFTLoss, self).__init__()
        assert len(fft_sizes) == len(hop_sizes) == len(win_lengths)
        self.stft_losses = torch.nn.ModuleList()
        for fs, ss, wl in zip(fft_sizes, hop_sizes, win_lengths):
            self.stft_losses.append(STFTLoss(fs, ss, wl))

    def forward(self, x, y):
        mr_loss = 0.0
        for f in self.stft_losses:
            mr_loss += f(x, y)
        return mr_loss / len(self.stft_losses)

class WSR_MGAN_Loss(nn.Module):
    def __init__(self, alpha1=1.0, alpha2=1.0, alpha3=1.0):
        super(WSR_MGAN_Loss, self).__init__()
        self.alpha1 = alpha1
        self.alpha2 = alpha2
        self.alpha3 = alpha3
        self.mrstft_loss = MultiResolutionSTFTLoss()

    def generator_loss(self, x, x_hat, d_fake):
        # x: clean, x_hat: enhanced
        l1_loss = F.l1_loss(x, x_hat)
        stft_loss = self.mrstft_loss(x, x_hat)
        adv_loss = F.mse_loss(d_fake, torch.ones_like(d_fake))
        
        total_loss = self.alpha1 * l1_loss + self.alpha2 * stft_loss + self.alpha3 * adv_loss
        return total_loss, l1_loss, stft_loss, adv_loss

    def discriminator_loss(self, d_real, d_fake, pesq_fake, d_mix=None, pesq_mix=None):
        loss_real = F.mse_loss(d_real, torch.ones_like(d_real))
        loss_fake = F.mse_loss(d_fake, pesq_fake)
        
        total_loss = loss_real + loss_fake
        if d_mix is not None and pesq_mix is not None:
            loss_mix = F.mse_loss(d_mix, pesq_mix)
            total_loss += loss_mix
            return total_loss, loss_real, loss_fake, loss_mix
        
        return total_loss, loss_real, loss_fake

if __name__ == "__main__":
    criterion = WSR_MGAN_Loss()
    x = torch.randn(2, 1, 16384)
    x_hat = torch.randn(2, 1, 16384)
    d_fake = torch.rand(2, 1)
    
    g_loss, l1, stft, adv = criterion.generator_loss(x, x_hat, d_fake)
    print(f"Generator Loss: {g_loss.item():.4f}")
