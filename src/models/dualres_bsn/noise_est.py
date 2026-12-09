import numpy as np

K = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], np.float64)


def estimateSigma(x, v): #estimate the noise standard deviation per band from a single image
    x = np.asarray(x, np.float64)
    v = np.asarray(v, bool)
    C, H, W = x.shape
    sigma = np.full(C, np.nan)
    if H < 3 or W < 3:
        return sigma

    #pixels whose whole 3x3 neighbourhood is valid
    ok = np.ones((H - 2, W - 2), bool)
    for dy in range(3):
        for dx in range(3):
            ok &= v[dy:dy + H - 2, dx:dx + W - 2]
    if ok.sum() < 50:
        return sigma

    for c in range(C):
        #filter the band with K
        filtered = np.zeros((H - 2, W - 2))
        for dy in range(3):
            for dx in range(3):
                filtered += K[dy, dx] * x[c, dy:dy + H - 2, dx:dx + W - 2]
        sigma[c] = 1.4826 * np.median(np.abs(filtered[ok])) / 6.0
    return sigma
