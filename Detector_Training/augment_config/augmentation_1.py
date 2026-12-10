"""Apply one of the seven RoDLA L3 distortions to an original-resolution detector page.
Based on the HG augmentation_1 implementation and RoDLA commit c159f7dcf723e6176abca2b37a48705e183cec5e.
"""
AUGMENT_CONFIG_API_VERSION = 1
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import tempfile
import uuid
import zipfile


import cv2
import ocrodeg
from filelock import FileLock
import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter

cv2.setNumThreads(1)

METHODS = ("watermark", "speckle", "texture", "background", "ink_bleeding", "ink_holdout", "illumination")
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


@dataclass
class AugmentConfig:
    prob: float
    degree: int
    background_dir: str
    methods: tuple = METHODS
    jpeg_roundtrip: bool = True
    jpeg_quality: int = 95

    def __post_init__(self):
        if not 0 <= self.prob <= 1:
            raise ValueError("prob must be in [0,1]")


# ----------------------------------------------------------------------------- RoDLA original (content.py)
def add_watermark(image, degree, watermark_text=None, rotation=True):
    if degree == 0:
        return image
    if watermark_text is None:
        watermark_text = "Watermark_just_for_test_in_order_to_see_if_this_works"
    degree = 2 * degree - 1
    scale_factor = degree + 1
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    pil_image = Image.fromarray(image)
    h, w = image.shape[:2]
    watermark_image = Image.new("RGBA", (int(w/scale_factor), int(h/scale_factor)), (0, 0, 0, 0))
    position = (np.random.randint(0, int(w/scale_factor)), np.random.randint(0, int(h/scale_factor)))
    font_color = (255, 0, 0)
    watermark_alpha = int(degree * (255/5))
    draw = ImageDraw.Draw(watermark_image)
    draw.text(position, watermark_text, fill=(*font_color, watermark_alpha))
    watermark_image = watermark_image.resize((w, h), Image.LANCZOS)
    if rotation:
        rotation_angle = np.random.randint(0, 360)
        watermark_image = watermark_image.rotate(rotation_angle, expand=False)
    watermarked_image = Image.alpha_composite(pil_image.convert("RGBA"), watermark_image)
    return cv2.cvtColor(np.array(watermarked_image), cv2.COLOR_RGBA2BGR)


def add_image_background(image, degree, file_list, background_path):
    if degree == 0:
        return image
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    pil_image = Image.fromarray(image).convert("RGBA")
    h, w = image.shape[:2]
    back_img_w, back_img_h = int(w / 5), int(h / 5)  # missing in RoDLA source
    background_numbers = 2 * degree - 1
    alpha_layer_original = Image.new("L", pil_image.size, 255)
    pil_image.putalpha(alpha_layer_original)
    background_image = pil_image.copy()
    for _ in range(background_numbers):
        file_name = random.choice(file_list)
        b_path = os.path.join(background_path, file_name)
        back_image = cv2.imread(b_path, cv2.IMREAD_UNCHANGED)
        back_image = cv2.cvtColor(back_image, cv2.COLOR_BGR2RGB)
        back_image = Image.fromarray(back_image)
        back_image = back_image.resize((int(w/5), int(h/5)), Image.LANCZOS)
        safe_area_w, safe_area_h = w - back_img_w, h - back_img_h
        offset_w, offset_h = int(safe_area_w * 0.4), int(safe_area_h * 0.4)
        position = (
            np.random.randint(offset_w, safe_area_w - offset_w),
            np.random.randint(offset_h, safe_area_h - offset_h)
        )
        background_image.paste(back_image, position)
    alpha_layer = Image.new("L", background_image.size, 100)
    background_image.putalpha(alpha_layer)
    image_with_background = Image.alpha_composite(pil_image, background_image)
    return cv2.cvtColor(np.array(image_with_background), cv2.COLOR_RGBA2BGR)


# ----------------------------------------------------------------------------- RoDLA original (noise.py)
def random_blotches(image, fgblobs, bgblobs, fgscale=5, bgscale=5):
    fg = (ocrodeg.random_blobs(image.shape[:2], fgblobs, fgscale) * 255)[:, :, np.newaxis]
    bg = 255 - (ocrodeg.random_blobs(image.shape[:2], bgblobs, bgscale) * 255)[:, :, np.newaxis]
    fg = fg.astype(np.uint8)
    bg = bg.astype(np.uint8)
    return np.minimum(np.maximum(image, fg), bg)


def apply_speckle(image, degree, density_basic=1e-4):
    if degree == 0:
        return image
    degree = 2 * degree - 1
    density = density_basic * degree
    return random_blotches(image, density, density)


def apply_texture(image, degree):
    if degree == 0:
        return image
    degree = 2 * degree - 1
    num_fibers = int(degree * 300)
    image_shape = image.shape[:2]
    scale_image = image.astype(np.float64)
    scale_image -= np.min(scale_image)
    if np.max(scale_image) != 0:
        scale_image /= np.max(scale_image)
    selector = ocrodeg.autoinvert(scale_image)
    paper = ocrodeg.make_fibrous_image(image_shape, num_fibers, 500, 0.01, limits=(0.0, 0.25), blur=0.5)
    ink = ocrodeg.make_multiscale_noise(image_shape, [1.0, 5.0, 10.0, 50.0], limits=(0.0, 0.5))
    paper = np.stack([paper] * 3, axis=-1)
    ink = np.stack([ink] * 3, axis=-1)
    printed = (selector * ink + (1 - selector) * (1-paper)) * 255
    return printed.astype(np.uint8)


# ----------------------------------------------------------------------------- RoDLA original (inconsistency.py)
def apply_ink_holdout(image, degree, iterations=1):
    if degree == 0:
        return image
    degree = 2 * degree - 1
    kernel_size = 2 * degree + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    large_image_shape = (image.shape[1] * 10, image.shape[0] * 10)
    image_large = cv2.resize(image, large_image_shape, interpolation=cv2.INTER_LINEAR)
    image_with_erosion_l = cv2.erode(image_large, kernel, iterations=iterations)
    return cv2.resize(image_with_erosion_l, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_LINEAR)


def apply_ink_bleeding(image, degree, iterations=1):
    if degree == 0:
        return image
    degree = 2 * degree - 1
    kernel_size = 2 * degree + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_CROSS, (kernel_size, kernel_size))
    large_image_shape = (image.shape[1] * 10, image.shape[0] * 10)
    image_large = cv2.resize(image, large_image_shape, interpolation=cv2.INTER_LINEAR)
    image_with_dilation_l = cv2.dilate(image_large, kernel, iterations=iterations, anchor=(0, 0))
    return cv2.resize(image_with_dilation_l, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_LINEAR)


def apply_illumination(image, degree):
    if degree == 0:
        return image
    degree = 2 * degree - 1
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    pil_image = Image.fromarray(image).convert("RGB")
    mask = Image.new('L', pil_image.size, color=255)
    draw = ImageDraw.Draw(mask)
    points = [(np.random.randint(mask.width), np.random.randint(mask.height)) for _ in range(5)]
    draw.polygon(points, fill=0)
    mask = mask.filter(ImageFilter.GaussianBlur(radius=50))
    shadow_light_switch = np.random.randint(2)
    if shadow_light_switch == 0:
        darker_image = ImageEnhance.Brightness(pil_image).enhance(255/10*(degree+1))
    else:
        darker_image = ImageEnhance.Brightness(pil_image).enhance(1/(degree+1))
    shadowed_image = Image.composite(pil_image, darker_image, mask)
    return cv2.cvtColor(np.array(shadowed_image), cv2.COLOR_RGB2BGR)


# ----------------------------------------------------------------------------- background staging
_BACKGROUND = None


def _image_folder(root):
    """Folder holding the background images: root itself or the single subfolder a ZIP wraps them in."""
    candidates = [root] + sorted(p for p in root.rglob("*") if p.is_dir())
    for folder in candidates:
        if (folder / "background.json").is_file() or any(
                p.suffix.lower() in IMAGE_SUFFIXES for p in folder.iterdir() if p.is_file()):
            return folder
    raise ValueError(f"No background images in {root}")


def prepare(config):
    """Stage the background folder or ZIP on local disk once (atomic; safe with many workers). Returns (dir, files)."""
    global _BACKGROUND
    source = Path(config.background_dir).expanduser()
    if _BACKGROUND is not None and _BACKGROUND[0] == source:
        return _BACKGROUND[1]
    if not (source.is_dir() or (source.is_file() and zipfile.is_zipfile(source))):
        raise FileNotFoundError(f"background_dir must be a folder or a .zip: {source}")
    local = Path(tempfile.gettempdir()) / ("benchmark_background_" + hashlib.sha256(str(source).encode()).hexdigest()[:12])
    with FileLock(str(local) + ".lock"):
        if not (local / ".complete").is_file():
            partial = local.with_name(local.name + ".partial_" + uuid.uuid4().hex)
            if source.is_dir():
                shutil.copytree(source, partial)
            else:
                with zipfile.ZipFile(source) as archive:
                    for member in archive.infolist():
                        target = (partial / member.filename).resolve()
                        if not target.is_relative_to(partial.resolve()):
                            raise ValueError(f"Unsafe path in {source}: {member.filename}")
                    archive.extractall(partial)
            (partial / ".complete").write_text("ok", encoding="utf-8")
            os.replace(partial, local)
    folder = _image_folder(local)
    listing = folder / "background.json"
    if listing.is_file():  # same list RoDLA sampled from
        files = json.loads(listing.read_text(encoding="utf-8"))
    else:
        files = sorted(p.name for p in folder.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
    missing = [name for name in files if not (folder / name).is_file()]
    if not files or missing:
        raise ValueError(f"Background images missing in {source}: {missing[:5]}")
    result = (str(folder), files)
    _BACKGROUND = (source, result)
    return result


# ----------------------------------------------------------------------------- entry point
def degrade(image, rng, config):
    """PIL RGB page (original size) -> PIL RGB page of the same size, one benchmark distortion applied."""
    if config.prob <= 0 or (config.prob < 1 and rng.random() >= config.prob):
        return image
    method = config.methods[int(rng.integers(len(config.methods)))]
    seed = int(rng.integers(0, 2**32 - 1))
    random.seed(seed)
    np.random.seed(seed)
    bgr = cv2.cvtColor(np.asarray(image.convert("RGB")), cv2.COLOR_RGB2BGR)
    if method == "watermark":
        out = add_watermark(bgr, config.degree)
    elif method == "background":
        folder, files = prepare(config)
        out = add_image_background(bgr, config.degree, files, folder)
    elif method == "speckle":
        out = apply_speckle(bgr, config.degree)
    elif method == "texture":
        out = apply_texture(bgr, config.degree)
    elif method == "ink_bleeding":
        out = apply_ink_bleeding(bgr, config.degree)
    elif method == "ink_holdout":
        out = apply_ink_holdout(bgr, config.degree)
    elif method == "illumination":
        out = apply_illumination(bgr, config.degree)
    else:
        raise ValueError(f"Unknown method {method}")
    if out.shape[:2] != bgr.shape[:2]:
        raise ValueError(f"{method} changed the page size")
    if config.jpeg_roundtrip:
        ok, encoded = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, config.jpeg_quality])
        if not ok:
            raise OSError("JPEG encode failed")
        out = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    return Image.fromarray(cv2.cvtColor(out, cv2.COLOR_BGR2RGB))
