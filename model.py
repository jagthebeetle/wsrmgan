import torch
import torch.nn as nn
import torch.nn.functional as F

class CausalConv1d(nn.Conv1d):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, dilation=1, groups=1, bias=True):
        self.__padding = (kernel_size - 1) * dilation
        super(CausalConv1d, self).__init__(
            in_channels, out_channels, kernel_size=kernel_size,
            stride=stride, padding=0, dilation=dilation,
            groups=groups, bias=bias)

    def forward(self, input):
        x = F.pad(input, (self.__padding, 0))
        return super(CausalConv1d, self).forward(x)

class CausalConvTranspose1d(nn.ConvTranspose1d):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, dilation=1, groups=1, bias=True):
        super(CausalConvTranspose1d, self).__init__(
            in_channels, out_channels, kernel_size=kernel_size,
            stride=stride, padding=0, dilation=dilation,
            groups=groups, bias=bias)
        self.__stride = stride
        self.__kernel_size = kernel_size

    def forward(self, input):
        result = super(CausalConvTranspose1d, self).forward(input)
        # trim the output to maintain causality
        trim = self.__kernel_size - self.__stride
        if trim > 0:
            return result[:, :, :-trim]
        return result

class SEB(nn.Module):
    def __init__(self, channels, reduction=16):
        super(SEB, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool1d(1)
        reduced_channels = max(1, channels // reduction)
        self.fc = nn.Sequential(
            nn.Linear(channels, reduced_channels, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(reduced_channels, channels, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1)
        return x * y.expand_as(x)

class Res2NetBlock1D(nn.Module):
    def __init__(self, in_channels, scale=4, dilation=2):
        super(Res2NetBlock1D, self).__init__()
        self.scale = scale
        assert in_channels % scale == 0, "in_channels must be divisible by scale"
        self.width = in_channels // scale
        
        self.convs = nn.ModuleList()
        self.bns = nn.ModuleList()
        for i in range(self.scale - 1):
            self.convs.append(CausalConv1d(self.width, self.width, kernel_size=3, dilation=dilation))
            self.bns.append(nn.BatchNorm1d(self.width))
            
    def forward(self, x):
        spx = torch.split(x, self.width, dim=1)
        out = []
        for i in range(self.scale):
            if i == 0:
                out.append(spx[i])
            elif i == 1:
                y = self.convs[i-1](spx[i])
                y = F.relu(self.bns[i-1](y))
                out.append(y)
            else:
                y = self.convs[i-1](spx[i] + out[i-1])
                y = F.relu(self.bns[i-1](y))
                out.append(y)
        return torch.cat(out, dim=1)

class EncoderBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(EncoderBlock, self).__init__()
        self.down_conv = CausalConv1d(in_channels, out_channels, kernel_size=4, stride=2)
        self.res2net = Res2NetBlock1D(out_channels, scale=4, dilation=2)
        self.seb = SEB(out_channels)
        self.conv1x1 = nn.Conv1d(out_channels, out_channels * 2, kernel_size=1)
        self.glu = nn.GLU(dim=1)
        
    def forward(self, x):
        x = self.down_conv(x)
        x = self.res2net(x)
        x = self.seb(x)
        x = self.conv1x1(x)
        x = self.glu(x)
        return x

class DecoderBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(DecoderBlock, self).__init__()
        self.conv1x1 = nn.Conv1d(in_channels, in_channels * 2, kernel_size=1)
        self.glu = nn.GLU(dim=1)
        self.up_conv = CausalConvTranspose1d(in_channels, out_channels, kernel_size=4, stride=2)
        
    def forward(self, x, skip):
        x = x + skip
        x = self.conv1x1(x)
        x = self.glu(x)
        x = self.up_conv(x)
        return x

class WSR_MGAN_Generator(nn.Module):
    def __init__(self, config="lite"):
        super(WSR_MGAN_Generator, self).__init__()
        self.H = 64
        self.C_m = 128 if config == "lite" else 768
        self.L = 8
        
        self.encoders = nn.ModuleList()
        in_c = 1
        out_channels_list = []
        for i in range(self.L):
            out_c = min((2 ** i) * self.H, self.C_m)
            self.encoders.append(EncoderBlock(in_c, out_c))
            out_channels_list.append(out_c)
            in_c = out_c
            
        self.gru1 = nn.GRU(input_size=in_c, hidden_size=in_c, num_layers=1, batch_first=True)
        self.gru2 = nn.GRU(input_size=in_c, hidden_size=in_c, num_layers=1, batch_first=True)
        
        self.decoders = nn.ModuleList()
        for i in range(self.L - 1, -1, -1):
            if i == 0:
                out_c = 1
            else:
                out_c = out_channels_list[i - 1]
            # Since we add skip connections (x + skip), in_channels and skip channels must match
            # Actually, `in_c` is the output from previous layer.
            # skip channels is out_channels_list[i].
            # If in_c != skip channels, addition is impossible!
            # Wait, in the very first decoder layer, the input is from GRU (channels = in_c). The skip connection is from the last encoder (channels = in_c).
            # So they match.
            self.decoders.append(DecoderBlock(in_c, out_c))
            in_c = out_c
            
    def forward(self, x):
        skips = []
        for encoder in self.encoders:
            x = encoder(x)
            skips.append(x)
            
        x = x.transpose(1, 2)
        x, _ = self.gru1(x)
        x, _ = self.gru2(x)
        x = x.transpose(1, 2)
        
        for i, decoder in enumerate(self.decoders):
            skip = skips[self.L - 1 - i]
            x = decoder(x, skip)
            
        return x

class MetricDiscriminator(nn.Module):
    def __init__(self):
        super(MetricDiscriminator, self).__init__()
        self.convs = nn.Sequential(
            nn.Conv1d(2, 16, kernel_size=3, stride=1, padding=1),
            nn.InstanceNorm1d(16),
            nn.PReLU(),
            nn.Conv1d(16, 32, kernel_size=3, stride=2, padding=1),
            nn.InstanceNorm1d(32),
            nn.PReLU(),
            nn.Conv1d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.InstanceNorm1d(64),
            nn.PReLU(),
            nn.Conv1d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.InstanceNorm1d(128),
            nn.PReLU(),
        )
        self.pool = nn.AdaptiveMaxPool1d(1)
        self.fc = nn.Sequential(
            nn.Linear(128, 64),
            nn.PReLU(),
            nn.Linear(64, 1),
            nn.Sigmoid()
        )
        
    def forward(self, x, y):
        xy = torch.cat([x, y], dim=1)
        out = self.convs(xy)
        out = self.pool(out).squeeze(-1)
        out = self.fc(out)
        return out

if __name__ == "__main__":
    model = WSR_MGAN_Generator(config="lite")
    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Lite Model Parameters: {num_params / 1e6:.2f} M")
    
    disc = MetricDiscriminator()
    print(f"Discriminator Parameters: {sum(p.numel() for p in disc.parameters()) / 1e6:.2f} M")
    
    x = torch.randn(2, 1, 16384)
    y = model(x)
    print(f"Input shape: {x.shape}, Output shape: {y.shape}")
