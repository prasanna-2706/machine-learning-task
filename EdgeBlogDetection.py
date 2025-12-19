"""
Advanced Multi-Scale Feature Detection Toolkit
"Unified Edge, Corner, and Blob Analysis on Diverse Images"

Save as: multi_scale_features.py
"""

import numpy as np
import cv2
from skimage import data, img_as_float, color
import matplotlib.pyplot as plt
from time import perf_counter
import math
import os

plt.rcParams['figure.figsize'] = (6,6)

# ---------------------- Image Path ----------------------
# 👉 Set your own image path here. Leave empty ("") to use skimage demo image.
IMG_PATH = "C:\\Users\\mohan\\Downloads\\vk.png"   # e.g. "C:/Users/you/Pictures/test.png" or "myphoto.jpg"

# ---------------------- Helpers ----------------------
def show(img, title=''):
    plt.figure(figsize=(6,6))
    if img.ndim == 2:
        plt.imshow(img, cmap='gray', vmin=0, vmax=1)
    else:
        plt.imshow(img)
    plt.title(title)
    plt.axis('off')
    plt.show()

def load_image():
    if IMG_PATH and os.path.exists(IMG_PATH):
        img_rgb = cv2.cvtColor(cv2.imread(IMG_PATH), cv2.COLOR_BGR2RGB)
        img_rgb = img_as_float(img_rgb)
        print(f"Loaded custom image: {IMG_PATH}")
    else:
        img_rgb = img_as_float(data.astronaut())
        print("No valid custom image found, using demo astronaut image.")
    return img_rgb

# ---------------------- Manual convolution & kernels ----------------------
def manual_convolve(image, kernel, border='constant'):
    if image.ndim != 2:
        raise ValueError("manual_convolve expects 2D image")
    h, w = image.shape
    kh, kw = kernel.shape
    pad_h, pad_w = kh//2, kw//2
    if border == 'constant':
        padded = np.pad(image, ((pad_h,pad_h),(pad_w,pad_w)), mode='constant', constant_values=0)
    else:
        padded = np.pad(image, ((pad_h,pad_h),(pad_w,pad_w)), mode=border)
    out = np.zeros_like(image, dtype=float)
    k = np.flipud(np.fliplr(kernel))
    for i in range(h):
        for j in range(w):
            out[i,j] = np.sum(padded[i:i+kh, j:j+kw] * k)
    return out

def gaussian_kernel(size, sigma):
    ax = np.arange(-size//2+1., size//2+1.)
    xx, yy = np.meshgrid(ax, ax)
    kernel = np.exp(-(xx**2 + yy**2)/(2.0*sigma**2))
    kernel /= np.sum(kernel)
    return kernel

def laplacian_of_gaussian_kernel(size, sigma):
    ax = np.arange(-size//2+1., size//2+1.)
    xx, yy = np.meshgrid(ax, ax)
    r2 = xx**2 + yy**2
    sigma2 = sigma*sigma
    factor = (r2 - 2*sigma2) / (sigma2**2)
    kernel = factor * np.exp(-r2/(2*sigma2))
    kernel -= kernel.mean()
    return kernel

def sobel_kernels():
    kx = np.array([[-1,0,1],[-2,0,2],[-1,0,1]], dtype=float)
    ky = np.array([[-1,-2,-1],[0,0,0],[1,2,1]], dtype=float)
    return kx, ky

# ---------------------- Edge detection primitives ----------------------
def gradient_and_orientation(img):
    kx, ky = sobel_kernels()
    Ix = manual_convolve(img, kx, border='reflect')
    Iy = manual_convolve(img, ky, border='reflect')
    G = np.sqrt(Ix**2 + Iy**2)
    theta = np.arctan2(Iy, Ix)
    return Ix, Iy, G, theta

def non_max_suppression_magnitude(G, theta):
    H, W = G.shape
    out = np.zeros_like(G)
    angle = (theta * 180.0 / np.pi) % 180
    for i in range(1, H-1):
        for j in range(1, W-1):
            a = angle[i,j]
            if (0 <= a < 22.5) or (157.5 <= a <= 180):
                q = G[i, j+1]; r = G[i, j-1]
            elif (22.5 <= a < 67.5):
                q = G[i+1, j-1]; r = G[i-1, j+1]
            elif (67.5 <= a < 112.5):
                q = G[i+1, j]; r = G[i-1, j]
            else:
                q = G[i-1, j-1]; r = G[i+1, j+1]
            if G[i,j] >= q and G[i,j] >= r:
                out[i,j] = G[i,j]
    return out

def hysteresis_thresholding(img, low, high):
    strong = img > high
    weak = (img >= low) & (img <= high)
    out = np.zeros_like(img, dtype=np.uint8)
    out[strong] = 1
    H, W = img.shape
    changed = True
    while changed:
        changed = False
        coords = np.argwhere(out==1)
        for r,c in coords:
            for dr in (-1,0,1):
                for dc in (-1,0,1):
                    rr, cc = r+dr, c+dc
                    if rr<0 or rr>=H or cc<0 or cc>=W: continue
                    if weak[rr,cc] and out[rr,cc]==0:
                        out[rr,cc] = 1
                        changed = True
    return out

# ---------------------- Harris corner detector ----------------------
def harris_response(img, k=0.04, window_sigma=1.5):
    kx, ky = sobel_kernels()
    Ix = manual_convolve(img, kx, border='reflect')
    Iy = manual_convolve(img, ky, border='reflect')
    Ixx = Ix*Ix
    Iyy = Iy*Iy
    Ixy = Ix*Iy
    size = int(2*math.ceil(3*window_sigma)+1)
    gk = gaussian_kernel(size, window_sigma)
    Sxx = manual_convolve(Ixx, gk, border='reflect')
    Syy = manual_convolve(Iyy, gk, border='reflect')
    Sxy = manual_convolve(Ixy, gk, border='reflect')
    R = (Sxx * Syy - Sxy**2) - k * (Sxx + Syy)**2
    return R

def nms_response(resp, radius=3, threshold=None):
    H,W = resp.shape
    out = np.zeros_like(resp, dtype=np.uint8)
    if threshold is None:
        threshold = resp.mean() + resp.std()
    for i in range(radius, H-radius):
        for j in range(radius, W-radius):
            window = resp[i-radius:i+radius+1, j-radius:j+radius+1]
            if resp[i,j] == window.max() and resp[i,j] > threshold:
                out[i,j] = 1
    return out

# ---------------------- Multi-scale LoG blobs ----------------------
def multiscale_log_blobs(img, min_sigma=1.6, max_sigma=16.0, num_scales=10, threshold=0.03):
    H,W = img.shape
    sigmas = np.geomspace(min_sigma, max_sigma, num_scales)
    space = np.zeros((num_scales, H, W), dtype=float)
    for s_idx, sigma in enumerate(sigmas):
        size = int(2*math.ceil(3*sigma)+1)
        logk = laplacian_of_gaussian_kernel(size, sigma)
        conv = manual_convolve(img, logk, border='reflect')
        conv = (sigma**2) * conv
        space[s_idx] = conv
    blobs = []
    for s in range(1, num_scales-1):
        for i in range(1,H-1):
            for j in range(1,W-1):
                val = space[s,i,j]
                if val > threshold:
                    if val == space[s, i-1:i+2, j-1:j+2].max():
                        if val >= space[s-1,i,j] and val >= space[s+1,i,j]:
                            blobs.append((i,j, sigmas[s]))
    return blobs, space, sigmas

# ---------------------- Unsharp mask ----------------------
def unsharp_mask(img, radius=1.2, amount=1.0):
    size = int(2*math.ceil(3*radius)+1)
    gk = gaussian_kernel(size, radius)
    blurred = manual_convolve(img, gk, border='reflect')
    mask = img - blurred
    out = img + amount * mask
    out = np.clip(out, 0, 1)
    return out

# ---------------------- MAIN pipeline ----------------------
def run_demo():
    img_rgb = load_image()
    img_gray = color.rgb2gray(img_rgb)

    show(img_rgb, "Original (color)")
    show(img_gray, "Original (grayscale)")

    # ---- edges ----
    t0 = perf_counter()
    Ix, Iy, G, theta = gradient_and_orientation(img_gray)
    nms = non_max_suppression_magnitude(G, theta)
    edges_manual = hysteresis_thresholding(nms, low=0.08, high=0.18)
    t_edges = perf_counter() - t0
    show(edges_manual, f"Manual edges time {t_edges*1000:.1f} ms")

    # ---- OpenCV Canny ----
    t0 = perf_counter()
    canny = cv2.Canny((img_gray*255).astype(np.uint8), 100, 200)
    canny = (canny>0).astype(np.uint8)
    t_canny = perf_counter() - t0
    show(canny, f"OpenCV Canny time {t_canny*1000:.1f} ms")

    # ---- Harris ----
    t0 = perf_counter()
    R = harris_response(img_gray, k=0.05, window_sigma=1.5)
    corners_manual = nms_response(R, radius=3, threshold=np.percentile(R, 99.5))
    t_harris = perf_counter() - t0
    show(corners_manual, f"Manual Harris time {t_harris*1000:.1f} ms")

    # ---- OpenCV Harris ----
    t0 = perf_counter()
    dst = cv2.cornerHarris((img_gray*255).astype(np.uint8), 2, 3, 0.05)
    dst_norm = cv2.normalize(dst, None, 0, 1.0, cv2.NORM_MINMAX)
    cv_corners = (dst_norm > 0.01).astype(np.uint8)
    t_cv_harris = perf_counter() - t0
    show(cv_corners, f"OpenCV Harris time {t_cv_harris*1000:.1f} ms")

    # ---- blobs ----
    t0 = perf_counter()
    blobs, space, sigmas = multiscale_log_blobs(img_gray, min_sigma=1.6, max_sigma=16.0, num_scales=12, threshold=0.03)
    t_blobs = perf_counter() - t0
    vis = img_rgb.copy()
    for (i,j,s) in blobs[:200]:
        r = int(s*math.sqrt(2))
        cv2.circle(vis, (j,i), max(1,r), (1,0,0), 1)
    show(vis, f"Manual LoG blobs time {t_blobs*1000:.1f} ms")

    # ---- OpenCV blobs ----
    params = cv2.SimpleBlobDetector_Params()
    params.filterByArea = True
    params.minArea = 5
    params.maxArea = 5000
    params.filterByCircularity = False
    params.filterByConvexity = False
    params.filterByInertia = False
    detector = cv2.SimpleBlobDetector_create(params)
    t0 = perf_counter()
    kps = detector.detect((img_gray*255).astype(np.uint8))
    t_cv_blobs = perf_counter() - t0
    vis2 = img_rgb.copy()
    for kp in kps:
        x, y = int(kp.pt[0]), int(kp.pt[1])
        r = int(kp.size/2)
        cv2.circle(vis2, (x,y), max(1,r), (0,1,0), 1)
    show(vis2, f"OpenCV blobs time {t_cv_blobs*1000:.1f} ms")

    # ---- unsharp ----
    t0 = perf_counter()
    enhanced = unsharp_mask(img_gray, radius=1.2, amount=1.5)
    t_unsharp = perf_counter() - t0
    show(enhanced, f"Unsharp mask time {t_unsharp*1000:.1f} ms")

    # ---- timings ----
    print("\nTimings (ms):")
    print(f"Manual edges: {t_edges*1000:.1f} | OpenCV Canny: {t_canny*1000:.1f}")
    print(f"Manual Harris: {t_harris*1000:.1f} | OpenCV Harris: {t_cv_harris*1000:.1f}")
    print(f"Manual LoG blobs: {t_blobs*1000:.1f} | OpenCV blobs: {t_cv_blobs*1000:.1f}")
    print(f"Unsharp mask: {t_unsharp*1000:.1f}")

if __name__ == "__main__":
    run_demo()
