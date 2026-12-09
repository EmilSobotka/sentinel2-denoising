import torch
import torch.nn as nn
import torch.nn.functional as F

N10 = 4  #B02 B03 B04 B08
N20 = 6  #B05 B06 B07 B8A B11 B12
MULT10 = 16  

C0_CONFIG = {"use_valid": True, "head": "gauss", "depth": 3, "fuse": "20m", "attn": False, "residual": False,
             "norm": "none"}


def softRange(x, low=-16.0, high=6.0): 
    x = low + F.softplus(x - low)
    return high - F.softplus(high - x)


class ConvBlock(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(cin, cout, 3, padding=1),
            nn.Identity(),
            nn.ReLU(inplace=True),
            nn.Conv2d(cout, cout, 3, padding=1),
            nn.Identity(),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.net(x)


class Up(nn.Module):
    def __init__(self, cin, cskip, cout):
        super().__init__()
        self.conv = nn.Conv2d(cin, cout, 3, padding=1)
        self.block = ConvBlock(cout + cskip, cout)

    def forward(self, x, skip):
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.block(torch.cat([self.conv(x), skip], dim=1))


class Trunk(nn.Module):
    def __init__(self, C):
        super().__init__()
        self.encs = nn.ModuleList([
            ConvBlock(2 * C, 4 * C),
            ConvBlock(4 * C, 8 * C),
            ConvBlock(8 * C, 8 * C),
        ])
        self.decs = nn.ModuleList([
            Up(8 * C, 8 * C, 4 * C),
            Up(4 * C, 4 * C, 2 * C),
            Up(2 * C, 2 * C, 2 * C),
        ])

    def forward(self, x):
        skips = [x]
        for enc in self.encs:
            x = enc(F.max_pool2d(x, 2))
            skips.append(x)

        for level, dec in enumerate(self.decs):
            x = dec(x, skips[-2 - level])
        return x


class DualResUNet(nn.Module):
    def __init__(self, base=64):
        super().__init__()
        C = base
        self.head = "gauss" 
        self.mult10 = MULT10
        self.stem10 = ConvBlock(N10 + 1, C)
        self.stem20 = ConvBlock(N20 + 1, C)
        self.fuse = ConvBlock(2 * C, 2 * C)
        self.trunk = Trunk(C)
        self.dec0 = Up(2 * C, C, C)
        self.head20 = nn.Conv2d(2 * C, 2 * N20, 1)
        self.head10 = nn.Conv2d(C, 2 * N10, 1)

    def forward(self, x10, x20, v10, v20):
        height, width = x10.shape[-2:]
        if height % MULT10 or width % MULT10:
            raise ValueError(f"10 m size {(height, width)} must be divisible by {MULT10}")
        if tuple(x20.shape[-2:]) != (height // 2, width // 2):
            raise ValueError(f"20 m size {tuple(x20.shape[-2:])} must be half the 10 m size {(height, width)}")

        #add validity masks as an extra channel and encode each grid
        x10 = torch.cat([x10, v10[:, None].to(x10.dtype)], dim=1)
        x20 = torch.cat([x20, v20[:, None].to(x20.dtype)], dim=1)
        fine = self.stem10(x10)
        coarse = self.stem20(x20)

        #join both on the 20 m grid
        fused = self.fuse(torch.cat([F.max_pool2d(fine, 2), coarse], dim=1))
        features20 = self.trunk(fused)
        features10 = self.dec0(features20, fine)
        out10 = self.head10(features10)
        out20 = self.head20(features20)
        return out10[:, :N10], out20[:, :N20], softRange(out10[:, N10:]), softRange(out20[:, N20:])


def build(cfg):
    for key, value in C0_CONFIG.items():
        if cfg.get(key) != value:
            raise ValueError(f"This release only supports the published C0 model ({key} = {cfg.get(key)!r})")
    return DualResUNet(base=int(cfg.get("base", 32)))
