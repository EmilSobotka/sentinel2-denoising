import torch
import torch.nn as nn
import torch.nn.functional as F

N_BANDS = 12
N_META = 18


def convBlock(cin, cout, stride):
    #3x3 conv, group norm and GELU
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, stride=stride, padding=1),
        nn.GroupNorm(8, cout),
        nn.GELU(),
    )


class CorrNetV2(nn.Module):
    def __init__(self, mean, std, K=12, dim=128, heads=4, t_layers=2, a_max=0.1, dropout=0.1,
                 darkveg=False, physics_meta=False, gain=False, spectra="identity", fine_temporal=True):
        super().__init__()

        #from old versions, needed for loading still
        oldOptions = darkveg or physics_meta or gain or spectra != "identity" or not fine_temporal #TODO remove 
        if K != N_BANDS or oldOptions:
            raise ValueError("This checkpoint uses an option that is not supported anymore")

        #per band mean and std to normalize
        self.register_buffer("mu", torch.tensor(mean, dtype=torch.float32).view(1, 1, -1, 1, 1))
        self.register_buffer("sd", torch.tensor(std, dtype=torch.float32).view(1, 1, -1, 1, 1))
        self.a_max = a_max

        self.encoder = nn.Sequential( #encode
            convBlock(25, 32, 1),
            convBlock(32, 64, 2),
            convBlock(64, 96, 2),
            convBlock(96, dim, 3),
        )

        #not used anymore
        self.darkveg = nn.Module() #TODO remove :(
        self.darkveg.register_parameter("a_r", nn.Parameter(torch.tensor(0.5)))
        self.darkveg.register_parameter("a_b", nn.Parameter(torch.tensor(0.25)))
        self.darkveg.register_parameter("t", nn.Parameter(torch.tensor(0.6)))

        #metadata embedding 
        self.meta = nn.Sequential(
            nn.Linear(N_META + 3, 64),
            nn.GELU(),
            nn.Linear(64, dim),
        )
        self.fine_projection = convBlock(96, dim, 1)

        #attention over the dates for every 80 m cell
        layer = nn.TransformerEncoderLayer(dim, heads, dim_feedforward=2 * dim, dropout=dropout,
                                           batch_first=True, norm_first=True)
        self.temporal = nn.TransformerEncoder(layer, t_layers, enable_nested_tensor=False)
        self.spatial = nn.Sequential(
            nn.Conv2d(dim, dim, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(dim, dim, 3, padding=1),
        )

        #correction value per band and 240 m cell
        self.head = nn.Sequential(
            nn.Linear(dim, dim),
            nn.GELU(),
            nn.Linear(dim, K),
        )

        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)
        self.register_buffer("S", torch.eye(N_BANDS))

    def forward(self, x, v, meta, pad):
        batch, dates, _, height, width = x.shape
        validity = v[:, :, None]

        #normalize and set invalid pixels to zero
        normalized = (x - self.mu) / self.sd * validity
        difference = (x[:, :1] - x) / 0.01 * (validity * validity[:, :1])

        #encode every date
        encoderInput = torch.cat([normalized, difference, validity], dim=2)
        encoderInput = encoderInput.reshape(batch * dates, -1, height, width)
        features = self.fine_projection(self.encoder[:3](encoderInput))
        channels, gridHeight, gridWidth = features.shape[1:]
        nCells = gridHeight * gridWidth
        features = features.reshape(batch, dates, channels, nCells).permute(0, 3, 1, 2)

        #only the first 14 metadata values are used rest ist old stuff
        metadata = F.pad(meta[..., :14], (0, N_META + 3 - 14))
        features = features + self.meta(metadata)[:, None]

        #every cell is its own sequence of dates for transformer
        tokens = features.reshape(batch * nCells, dates, channels)
        paddingMask = pad[:, None].expand(batch, nCells, dates).reshape(batch * nCells, dates)
        temporalOutput = self.temporal(tokens, src_key_padding_mask=paddingMask)
        target = temporalOutput[:, 0].reshape(batch, gridHeight, gridWidth, channels)
        target = target.permute(0, 3, 1, 2)
        target = F.avg_pool2d(target, 3)
        target = target + self.spatial(target)

        #correction per band
        cells = self.head(target.permute(0, 2, 3, 1))
        cells = (self.a_max * torch.tanh(cells)).permute(0, 3, 1, 2)

        #back to the original image size
        delta = F.interpolate(cells.contiguous(), size=(height, width), mode="bilinear", align_corners=False)

        return {"x_hat": x[:, 0] - delta, "delta": delta, "c": cells}
