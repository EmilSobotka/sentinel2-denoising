import math

import numpy as np
from pyproj import Transformer

#GROUNDED accepts vegetation and bare soil
SCL_FOOTPRINT_OK = (4, 5)


def plotXy(lon, lat, crs):
    #longitude and latitude -> x, y in the coordinate system of the image
    transformer = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
    return transformer.transform(lon, lat)


def footprintWeights(x, y, sizeM, left, top, shape, res=20.0):
    height, width = shape

    #edges of the field
    x0 = x - sizeM / 2
    x1 = x + sizeM / 2
    y0 = y - sizeM / 2
    y1 = y + sizeM / 2

    #pixel range that covers the field
    epsilon = 1e-6
    col0 = math.floor((x0 - left) / res)
    col1 = math.floor((x1 - left - epsilon) / res)
    row0 = math.floor((top - y1) / res)
    row1 = math.floor((top - y0 - epsilon) / res)
    if row0 < 0 or col0 < 0 or row1 >= height or col1 >= width:
        return None

    #keep the pixels whose centre is inside the field
    rows = []
    cols = []
    for row in range(row0, row1 + 1):
        for col in range(col0, col1 + 1):
            centreX = left + col * res + res / 2
            centreY = top - row * res - res / 2
            if x0 <= centreX < x1 and y0 < centreY <= y1:
                rows.append(row)
                cols.append(col)

    #field smaller than a pixel and no centre inside: use the pixel that contains the field centre
    if not rows:
        row = math.floor((top - y) / res)
        col = math.floor((x - left) / res)
        if row < 0 or row >= height or col < 0 or col >= width:
            return None
        rows = [row]
        cols = [col]

    weights = np.full(len(rows), 1.0 / len(rows))
    return np.asarray(rows), np.asarray(cols), weights


def footprintOk(scl, rows, cols):
    #True if every pixel of the footprint is vegetation or bare soil
    return bool(np.isin(scl[rows, cols], SCL_FOOTPRINT_OK).all())


def reduceStack(stack, rows, cols, weights):
    pixels = stack[:, rows, cols]
    spectrum = (pixels * weights[None]).sum(axis=1)
    spectrum[~np.isfinite(pixels).all(axis=1)] = np.nan
    return spectrum