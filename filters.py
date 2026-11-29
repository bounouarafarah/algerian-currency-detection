"""Basic spatial and frequency-domain filters used in the project."""

import cv2
import numpy as np


def to_grayscale(image: np.ndarray) -> np.ndarray:
    """Convert a BGR image to grayscale."""
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def apply_low_pass_filter(gray_image: np.ndarray) -> np.ndarray:
    """Reduce high-frequency noise using a Gaussian low-pass filter."""
    return cv2.GaussianBlur(gray_image, (9, 9), 0)


def apply_high_pass_filter(gray_image: np.ndarray) -> np.ndarray:
    """Highlight fine details by subtracting a blurred image."""
    blurred = cv2.GaussianBlur(gray_image, (9, 9), 0)
    return cv2.subtract(gray_image, blurred)


def apply_fourier_transform(gray_image: np.ndarray) -> np.ndarray:
    """Return an 8-bit magnitude spectrum of the 2-D Fourier transform."""
    spectrum = np.fft.fft2(gray_image)
    shifted = np.fft.fftshift(spectrum)
    magnitude = 20 * np.log(np.abs(shifted) + 1)
    return np.asarray(np.clip(magnitude, 0, 255), dtype=np.uint8)
