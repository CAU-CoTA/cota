"""Every clean page gets ONE of the 7 benchmark distortions (RoDLA original, L3).

[출처] RoDLA perturbation (github.com/yufanchen96/RoDLA, commit c159f7dcf723e6176abca2b37a48705e183cec5e),
  벤치마크 생성 = Perturbation/perturb.py apply --original, 강도 L3 고정.
  아래 7개 함수 본문은 RoDLA 원본 그대로이고(save_path 분기만 제거), 벤치마크 생성 때 적용한 보정만 똑같이 넣었습니다:
    - background: 원본에 없는 back_img_w/back_img_h = 페이지 W/5, H/5
    - 매 호출 random / np.random 시드 고정 (ocrodeg 포함)
  벤치마크와 같게: BGR uint8 로 처리 -> 결과를 .jpg(cv2 기본 품질 95)로 인코딩/디코딩.
[적용] 원본 해상도 페이지 -> 7종 중 하나 균등 선택 -> 이후 clean 과 같은 512 letterbox -> 256 전처리.
  7종 모두 기하를 바꾸지 않으므로 GT heatmap/teacher code 는 clean 페이지 기준 그대로입니다.
[필요] ocrodeg(speckle, texture)·opencv 가 없으면 이 파일을 불러올 때 고정 버전을 자동 설치합니다. background_dir 에 배경 이미지 폴더 또는 .zip 을 지정하세요. 처음 한 번 임시 폴더로 복사·압축 해제합니다.
[속도] 각 DataLoader worker 의 OpenCV 내부 스레드를 1개로 제한합니다(worker 수로 병렬화, 과다 스레드 경합 방지).
"""
AUGMENT_CONFIG_API_VERSION = 1
from dataclasses import dataclass
import hashlib
import json
import importlib
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import tempfile
import uuid
import zipfile


def _require(module, requirement):
    """Import a dependency of this augment, installing its pinned requirement once if missing."""
    try:
        return importlib.import_module(module)
    except ImportError:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", requirement], check=True)
        importlib.invalidate_caches()
        return importlib.import_module(module)


cv2 = _require("cv2", "opencv-python-headless>=4.8")
ocrodeg = _require("ocrodeg", "ocrodeg @ https://github.com/NVlabs/ocrodeg/archive/21109cb4ea0ff90306658e904a3a7b36c1e4f6b7.zip")
import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter

cv2.setNumThreads(1)

METHODS = ("watermark", "speckle", "texture", "background", "ink_bleeding", "ink_holdout", "illumination")
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


@dataclass
class AugmentConfig:
    methods: tuple = METHODS      # 매 페이지 이 중 하나를 균등 확률로 적용 (clean 없음)
    degree: int = 3               # 벤치마크 = L3
    background_dir: str = ""      # 노트북의 resources 에서 지정
    jpeg_roundtrip: bool = True   # 벤치마크 이미지는 .jpg 로 저장됨
    jpeg_quality: int = 95        # cv2.imencode('.jpg') 기본값
    prob: float = 1.0             # Apply corruption; otherwise return the original image.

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
    if _BACKGROUND is not None:
        return _BACKGROUND
    source = Path(config.background_dir).expanduser()
    if not (source.is_dir() or (source.is_file() and zipfile.is_zipfile(source))):
        raise FileNotFoundError(f"background_dir must be a folder or a .zip: {source}")
    local = Path(tempfile.gettempdir()) / ("benchmark_background_" + hashlib.sha256(str(source).encode()).hexdigest()[:12])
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
        try:
            os.replace(partial, local)
        except OSError:  # another worker finished first
            shutil.rmtree(partial, ignore_errors=True)
    folder = _image_folder(local)
    listing = folder / "background.json"
    if listing.is_file():  # same list RoDLA sampled from
        files = json.loads(listing.read_text(encoding="utf-8"))
    else:
        files = sorted(p.name for p in folder.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
    missing = [name for name in files if not (folder / name).is_file()]
    if not files or missing:
        raise ValueError(f"Background images missing in {source}: {missing[:5]}")
    _BACKGROUND = (str(folder), files)
    return _BACKGROUND


# ----------------------------------------------------------------------------- entry point
def choose_method(rng, config):
    if config.prob <= 0 or (config.prob < 1 and rng.random() >= config.prob):
        return None
    return config.methods[int(rng.integers(len(config.methods)))]


def _render(image, method, rng, config):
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
    return out


def encode_variant(image, method, rng, config):
    out = _render(image, method, rng, config)
    extension, options = ((".jpg", [cv2.IMWRITE_JPEG_QUALITY, config.jpeg_quality])
                          if config.jpeg_roundtrip else (".png", [cv2.IMWRITE_PNG_COMPRESSION, 1]))
    ok, encoded = cv2.imencode(extension, out, options)
    if not ok:
        raise OSError(f"Failed to encode {method} as {extension}")
    return encoded.tobytes()


def decode_variant(data):
    out = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
    if out is None:
        raise ValueError("Invalid encoded augmentation")
    return Image.fromarray(cv2.cvtColor(out, cv2.COLOR_BGR2RGB))


def degrade(image, rng, config):
    """PIL RGB page -> PIL RGB page with one randomly selected distortion."""
    method = choose_method(rng, config)
    if method is None:
        return image
    if config.jpeg_roundtrip:
        return decode_variant(encode_variant(image, method, rng, config))
    return Image.fromarray(cv2.cvtColor(_render(image, method, rng, config), cv2.COLOR_BGR2RGB))
