"""Image preprocessing and augmentation, following Kraft et al. (2022).

Preprocessing (all images):
    * Resize so the shorter side matches the target size, preserving aspect
      ratio (180 px, the mean width of the training images in the paper).
    * Pad the longer side with the *mode* (most frequent) pixel value so the
      result is a square image.
    * Min-max normalize pixel values to [0, 1] per image.
    * Grayscale images are replicated to 3 channels for the ResNet base.

Training-only augmentations (applied sparingly, per the paper):
    * Horizontal / vertical flip
    * Translation along the shorter side only (no pixel clipping)
    * Zoom in the range [0.6, 1.4]
    * Rotation of +/- 10 degrees
    * Brightness scaling in [0.95, 1.1]
"""

import numpy as np
import cv2


def get_new_dims(height, width, target_h, target_w):
    """Target dimensions preserving the aspect ratio of the input image."""
    if height > width:
        new_h = target_h
        new_w = int(round(width * target_h / height))
    else:
        new_w = target_w
        new_h = int(round(height * target_w / width))
    return new_h, new_w


def mode_pixel_value(img):
    """Most frequent pixel value across all channels of the image."""
    values = []
    for chan in range(img.shape[2]):
        hist = cv2.calcHist([img], [chan], None, [256], [0, 256])
        values.append(np.argmax(hist))
    return int(np.argmax(np.bincount(values)))


def resize_with_border(img, target_h, target_w, border="mode"):
    """Resize preserving aspect ratio, pad the longer side to a square.

    Padding uses the mode pixel value of the original image by default,
    matching the paper's preprocessing.
    """
    new_h, new_w = get_new_dims(img.shape[0], img.shape[1], target_h, target_w)
    resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
    pad_h = target_h - new_h
    pad_w = target_w - new_w
    if pad_h == 0 and pad_w == 0:
        return resized
    if border == "mode":
        value = mode_pixel_value(img)
        if img.shape[2] == 1:
            value = (value,)
        else:
            value = (value,) * img.shape[2]
    elif border == "black":
        value = 0
    elif border == "white":
        value = 255
    else:
        raise ValueError(f"Unknown border value: {border}")
    return cv2.copyMakeBorder(
        resized, 0, pad_h, 0, pad_w, cv2.BORDER_CONSTANT, value=value
    )


def min_max_normalize(img):
    """Scale pixel values to [0, 1] per image."""
    img = img.astype(np.float32)
    min_v = img.min()
    max_v = img.max()
    if max_v > min_v:
        img = (img - min_v) / (max_v - min_v)
    else:
        img = img * 0.0
    return img


def to_rgb(img):
    """Replicate a single-channel image to 3 channels."""
    if img.shape[2] == 1:
        img = np.repeat(img, 3, axis=2)
    return img


class Compose:
    """Applies a list of transforms in order, then resizes/pads/normalizes."""

    def __init__(self, transforms, img_shape=(180, 180), border="mode"):
        self.transforms = transforms
        self.img_shape = img_shape
        self.border = border

    def __call__(self, img):
        for t in self.transforms:
            img = t(img)
        img = resize_with_border(img, self.img_shape[0], self.img_shape[1], self.border)
        img = min_max_normalize(img)
        img = to_rgb(img)
        return np.moveaxis(img, 2, 0)  # HWC -> CHW


class FlipHorizontal:
    def __call__(self, img):
        return np.fliplr(img)


class FlipVertical:
    def __call__(self, img):
        return np.flipud(img)


class Translate:
    """Translate the image along its shorter side by up to 25%.

    The translated area is filled with the mode pixel value (no clipping),
    as described in the paper.
    """

    def __init__(self, max_shift=0.25):
        self.max_shift = max_shift

    def __call__(self, img):
        h, w = img.shape[:2]
        if h < w:
            shift = int(np.random.uniform(-self.max_shift, self.max_shift) * h)
            pad_top, pad_bottom, pad_left, pad_right = max(shift, 0), max(-shift, 0), 0, 0
        else:
            shift = int(np.random.uniform(-self.max_shift, self.max_shift) * w)
            pad_top, pad_bottom, pad_left, pad_right = 0, 0, max(shift, 0), max(-shift, 0)
        if shift == 0:
            return img
        value = mode_pixel_value(img)
        if img.shape[2] == 1:
            value = (value,)
        else:
            value = (value,) * img.shape[2]
        return cv2.copyMakeBorder(
            img, pad_top, pad_bottom, pad_left, pad_right,
            cv2.BORDER_CONSTANT, value=value,
        )


class Zoom:
    """Random zoom in [zoom_min, zoom_max], border filled with mode value."""

    def __init__(self, zoom_range=(0.6, 1.4)):
        self.zoom_range = zoom_range

    def __call__(self, img):
        zoom = np.random.uniform(*self.zoom_range)
        h, w = img.shape[:2]
        new_h, new_w = int(round(h * zoom)), int(round(w * zoom))
        value = mode_pixel_value(img)
        if img.shape[2] == 1:
            value = (value,)
        else:
            value = (value,) * img.shape[2]
        if zoom > 1.0:
            # Zoom in: crop a centered window
            top = (new_h - h) // 2
            left = (new_w - w) // 2
            return img[top : top + h, left : left + w]
        # Zoom out: pad around the scaled image
        scaled = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
        pad_h = h - new_h
        pad_w = w - new_w
        return cv2.copyMakeBorder(
            scaled,
            pad_h // 2,
            pad_h - pad_h // 2,
            pad_w // 2,
            pad_w - pad_w // 2,
            cv2.BORDER_CONSTANT,
            value=value,
        )


class Rotate:
    """Rotate by up to +/- max_rotation degrees, border = mode value."""

    def __init__(self, max_rotation=10):
        self.max_rotation = max_rotation

    def __call__(self, img):
        angle = np.random.uniform(-self.max_rotation, self.max_rotation)
        h, w = img.shape[:2]
        center = (w / 2, h / 2)
        matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
        value = mode_pixel_value(img)
        if img.shape[2] == 1:
            value = (value,)
        else:
            value = (value,) * img.shape[2]
        return cv2.warpAffine(img, matrix, (w, h), borderValue=value)


class ChangeBrightness:
    """Scale brightness by a random factor in [low, high]."""

    def __init__(self, brightness_range=(0.95, 1.1)):
        self.brightness_range = brightness_range

    def __call__(self, img):
        factor = np.random.uniform(*self.brightness_range)
        img = img.astype(np.float32) * factor
        return np.clip(img, 0, 255).astype(np.uint8)


def get_transforms(augmentations=None, img_shape=(180, 180), border="mode",
                   zoom_range=(0.6, 1.4), brightness_range=(0.95, 1.1),
                   max_rotation=10):
    """Build train and eval transform pipelines.

    Parameters
    ----------
    augmentations : list of str or None
        Any of: flip, translate, zoom, rotate, brightness. None = no
        augmentation (eval pipeline).
    """
    train_transforms = []
    if augmentations:
        for aug in augmentations:
            if aug in ("flip", "flip_both"):
                train_transforms.extend([FlipHorizontal(), FlipVertical()])
            elif aug == "flip_horizontal":
                train_transforms.append(FlipHorizontal())
            elif aug == "flip_vertical":
                train_transforms.append(FlipVertical())
            elif aug == "translate":
                train_transforms.append(Translate())
            elif aug == "zoom":
                train_transforms.append(Zoom(zoom_range))
            elif aug == "rotate":
                train_transforms.append(Rotate(max_rotation))
            elif aug == "brightness":
                train_transforms.append(ChangeBrightness(brightness_range))
            else:
                raise ValueError(f"Unknown augmentation: {aug}")
    train = Compose(train_transforms, img_shape, border)
    eval_ = Compose([], img_shape, border)
    return train, eval_