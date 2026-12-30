import numpy as np
def number_plots(r,c):
    a=np.arange(1,r*c+1)
    return a.reshape(r,c)
numberplots=number_plots(2,3)
print(number_plots)
def corner_block(grid,k):
    return grid[-k:,-k:]
print(corner_block(numberplots,2))
def to_weeks(daily):
    fd=(len(daily)//7)*7
    return daily[:fd].reshape(-1,7)
print(to_weeks(np.arange(16)))
def repair(readings):
    mask=readings>=0
    readings[~mask]=np.mean(readings[mask])
    return readings
print(repair(np.array([10.0,-1,20])))
def irrigation_days(moisture,limit=30):
    mask=moisture<limit
    return np.sum(mask,axis=1)
print(irrigation_days(np.array([[20, 35, 25], [40, 50, 60]])))
def dry_fields(moisture, limit=30):
    avg = np.mean(moisture, axis=1)
    mask = avg < limit
    rows = np.arange(len(avg))
    return rows[mask]
def broadcast_shape(a, b):
    length = max(len(a), len(b))
    a = (1,) * (length - len(a)) + a
    b = (1,) * (length - len(b)) + b
    result = []
    for x, y in zip(reversed(a), reversed(b)):
        if x == y:
            result.append(x)
        elif x == 1:
            result.append(y)
        elif y == 1:
            result.append(x)
        else:
            return None
    return tuple(reversed(result))
print(broadcast_shape((4, 7), (4, 1)))
def calibrate(readings, error):
    error = error.reshape(-1, 1)
    return readings - error
readings = np.array([
    [10, 20],
    [30, 40]
])
error = np.array([1, 5])
print(calibrate(readings, error))
def standardise(X):
    mean = np.mean(X, axis=0)
    std = np.std(X, axis=0)
    std[std == 0] = 1
    return (X - mean) / std
X = np.array([
    [1.0, 5],
    [3.0, 5]
])
print(standardise(X))
def to_gray(img):
    weights = np.array([0.299, 0.587, 0.114])
    gray = np.sum(img * weights, axis=2)
    return np.rint(gray).astype(np.uint8)
def brighten(img, amount):
    img = img.astype(int)
    result = img + amount
    result = np.clip(result, 0, 255)
    return result.astype(np.uint8)
img = np.array([
    [[100, 150, 200], [255, 0, 0]],
    [[0, 255, 0], [0, 0, 255]]
], dtype=np.uint8)
result = to_gray(img)
print(result)
print(result.shape)
print(result.dtype)
img = np.array([100, 250], dtype=np.uint8)
print(brighten(img, 60))
import numpy as np
def centre_mirror(img, size):
    h, w = img.shape[:2]
    top = (h - size) // 2
    left = (w - size) // 2
    cropped = img[top:top + size, left:left + size]
    return np.fliplr(cropped)
img = np.arange(16).reshape(4, 4)
result = centre_mirror(img, 2)
print(result)
def fast_distances(plants, pump):
    difference = plants - pump
    squared = difference ** 2
    total = np.sum(squared, axis=1)
    return np.sqrt(total)
plants = np.array([
    [3, 4],
    [0, 0]
])
pump = np.array([0, 0])
result = fast_distances(plants, pump)
print(result)