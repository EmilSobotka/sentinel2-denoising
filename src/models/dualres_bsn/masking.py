import torch


def columnValid(v10, v20): #check if 20m and all 10m valid
    B = v10.shape[0]
    h, w = v20.shape[-2:]
    block = v10.reshape(B, h, 2, w, 2).all(dim=4).all(dim=2)
    return v20 & block


def up2(mask): #upsample 20 m mask to 10 m mask
    return mask.repeat_interleave(2, dim=-2).repeat_interleave(2, dim=-1)


def gridSites(v10, v20, k, oy, ox): 
    h, w = v20.shape[-2:]
    rows = torch.arange(h, device=v20.device)[:, None]
    cols = torch.arange(w, device=v20.device)[None, :]
    onGrid = (rows % k == oy) & (cols % k == ox)
    return columnValid(v10, v20) & onGrid[None]


def findSources(b, y, x, okSource, radius, tries, generator):
    device = okSource.device
    n = b.numel()
    h, w = okSource.shape[-2:]

    #try a few random offsets per column
    dy = torch.randint(-radius, radius + 1, (n, tries), generator=generator, device=device)
    dx = torch.randint(-radius, radius + 1, (n, tries), generator=generator, device=device)
    sy = y[:, None] + dy
    sx = x[:, None] + dx
    inside = (sy >= 0) & (sy < h) & (sx >= 0) & (sx < w)
    sy = sy.clamp(0, h - 1)
    sx = sx.clamp(0, w - 1)

    #an offset is usable if it is inside the image and the source column is valid and not hidden
    ok = inside & okSource[b[:, None].expand(-1, tries), sy, sx]
    found = ok.any(dim=1)

    #take the first usable offset of every column
    first = ok.float().argmax(dim=1)
    rows = torch.arange(n, device=device)
    return sy[rows, first], sx[rows, first], found


def hideColumns(x10, x20, v10, v20, sites, radius=3, tries=16, generator=None): 
    hidden20 = sites.clone()
    hidden10 = up2(hidden20)
    b, y, x = hidden20.nonzero(as_tuple=True) 
    okSource = columnValid(v10, v20) & ~hidden20
    sy, sx, found = findSources(b, y, x, okSource, radius, tries, generator)
    zero = torch.zeros(1, device=x20.device, dtype=x20.dtype)

    out20 = x20.clone()
    out20[b, :, y, x] = torch.where(found[:, None], x20[b, :, sy, sx], zero)

    out10 = x10.clone() 
    for a in (0, 1):
        for c in (0, 1):
            source = torch.where(found[:, None], x10[b, :, 2 * sy + a, 2 * sx + c], zero)
            out10[b, :, 2 * y + a, 2 * x + c] = source

    return out10, out20, hidden10, hidden20, int((~found).sum())
