import numpy as np
import cv2
from skimage import data, img_as_float, color
import matplotlib.pyplot as plt
from time import perf_counter

# ---------- Visualization helper ----------
def show(img, title=''):
    plt.figure(figsize=(6,6))
    if img.ndim == 2:
        plt.imshow(img, cmap='gray')
    else:
        plt.imshow(img)
    plt.title(title)
    plt.axis('off')
    plt.show()

# ---------- Manual convolution ----------
def manual_convolve(image, kernel):
    if image.ndim == 2:
        return _conv_single_channel(image, kernel)
    else:
        out = np.zeros_like(image)
        for c in range(image.shape[2]):
            out[:,:,c] = _conv_single_channel(image[:,:,c], kernel)
        return out

def _conv_single_channel(img, kernel):
    h, w = img.shape
    kh, kw = kernel.shape
    pad_h, pad_w = kh // 2, kw // 2
    padded = np.pad(img, ((pad_h,pad_h),(pad_w,pad_w)), mode='constant', constant_values=0)
    out = np.zeros_like(img)
    k = np.flipud(np.fliplr(kernel))  # convolution kernel flip
    for i in range(h):
        for j in range(w):
            out[i,j] = np.sum(padded[i:i+kh, j:j+kw] * k)
    return out

# ---------- Kernels ----------
def mean_kernel(size):
    return np.ones((size,size), dtype=float) / (size*size)

def gaussian_kernel(size, sigma=1.0):
    ax = np.arange(-size//2 + 1., size//2 + 1.)
    xx, yy = np.meshgrid(ax, ax)
    kernel = np.exp(-(xx**2 + yy**2)/(2.*sigma**2))
    return kernel / np.sum(kernel)

def sharpen_kernel():
    return np.array([[0,-1,0],[-1,5,-1],[0,-1,0]], dtype=float)

def emboss_kernel():
    return np.array([[-2,-1,0],[-1,1,1],[0,1,2]], dtype=float)

def sobel_kernels():
    kx = np.array([[-1,0,1],[-2,0,2],[-1,0,1]], dtype=float)
    ky = np.array([[-1,-2,-1],[0,0,0],[1,2,1]], dtype=float)
    return kx, ky

# ---------- Metrics ----------
def mse(a,b):
    return np.mean((a-b)**2)

def psnr(a,b):
    m = mse(a,b)
    if m == 0: return float("inf")
    return 20*np.log10(1.0/np.sqrt(m))

# ---------- Main ----------
if __name__ == "__main__":
    img_rgb = img_as_float(data.astronaut())
    img_gray = color.rgb2gray(img_rgb)

    show(img_rgb, "Original (Color)")
    show(img_gray, "Original (Gray)")

    filters = {
        'mean_5': mean_kernel(5),
        'gauss_7_sigma1.2': gaussian_kernel(7, 1.2),
        'sharpen_3': sharpen_kernel(),
        'emboss_3': emboss_kernel()
    }
    kx, ky = sobel_kernels()
    results = []

    # ---- Compare filters ----
    for name, k in filters.items():
        t0 = perf_counter()
        man = manual_convolve(img_gray, k)
        manual_time = perf_counter() - t0

        t0 = perf_counter()
        cv = cv2.filter2D((img_gray*255).astype(np.uint8), -1, (k*255).astype(np.float32))
        cv = cv.astype(float)/255.0
        cv_time = perf_counter() - t0

        man = np.clip(man,0,1)
        cv = np.clip(cv,0,1)
        results.append((name, manual_time, cv_time, mse(man,cv), psnr(man,cv)))

        show(man, f"Manual {name}")
        show(cv, f"OpenCV {name}")
        show(np.abs(man-cv), f"Difference {name}")

    # ---- Sobel edge ----
    t0 = perf_counter()
    sx = manual_convolve(img_gray, kx)
    sy = manual_convolve(img_gray, ky)
    man_sobel = np.sqrt(sx**2+sy**2)
    manual_time = perf_counter() - t0

    t0 = perf_counter()
    sobx = cv2.Sobel((img_gray*255).astype(np.uint8), cv2.CV_64F, 1, 0, ksize=3)
    soby = cv2.Sobel((img_gray*255).astype(np.uint8), cv2.CV_64F, 0, 1, ksize=3)
    cv_sobel = np.sqrt(sobx**2+soby**2)/255.0
    cv_time = perf_counter() - t0

    man_sobel = np.clip(man_sobel,0,1)
    cv_sobel = np.clip(cv_sobel,0,1)
    results.append(("sobel_3", manual_time, cv_time, mse(man_sobel,cv_sobel), psnr(man_sobel,cv_sobel)))

    show(man_sobel,"Manual Sobel")
    show(cv_sobel,"OpenCV Sobel")
    show(np.abs(man_sobel-cv_sobel),"Difference Sobel")

    # ---- Color Gaussian ----
    gk = gaussian_kernel(7, 1.2)
    t0 = perf_counter()
    man_col = manual_convolve(img_rgb, gk)
    manual_time = perf_counter() - t0

    t0 = perf_counter()
    cv_col = cv2.GaussianBlur((img_rgb*255).astype(np.uint8),(7,7),1.2).astype(float)/255.0
    cv_time = perf_counter() - t0

    man_col = np.clip(man_col,0,1)
    cv_col = np.clip(cv_col,0,1)
    results.append(("gauss_color", manual_time, cv_time, mse(man_col,cv_col), psnr(man_col,cv_col)))

    show(man_col,"Manual Gaussian Color")
    show(cv_col,"OpenCV Gaussian Color")
    show(np.abs(man_col-cv_col),"Difference Gaussian Color")

    # ---- Summary ----
    print(f"{'filter':20s} | {'manual(ms)':>10s} | {'opencv(ms)':>10s} | {'MSE':>10s} | {'PSNR(dB)':>9s}")
    for name, mt, ot, err, snr in results:
        print(f"{name:20s} | {mt*1000:10.2f} | {ot*1000:10.2f} | {err:10.6f} | {snr:9.2f}")
