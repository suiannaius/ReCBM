from __future__ import annotations

import io
from dataclasses import dataclass
from typing import Callable, Dict, Iterable, List

from PIL import Image, ImageDraw, ImageEnhance, ImageFilter


SEVERITIES = (1, 2, 3, 4, 5)


@dataclass(frozen=True)
class CorruptionSpec:
    name: str
    severity_values: Dict[int, float]
    apply: Callable[[Image.Image, float], Image.Image]


def _validate_severity(severity: int) -> int:
    severity = int(severity)
    if severity not in SEVERITIES:
        raise ValueError(f"severity must be one of {SEVERITIES}, got {severity}")
    return severity


def _gaussian_blur(image: Image.Image, radius: float) -> Image.Image:
    return image.filter(ImageFilter.GaussianBlur(radius=float(radius)))


def _brightness_down(image: Image.Image, factor: float) -> Image.Image:
    return ImageEnhance.Brightness(image).enhance(float(factor))


def _contrast_down(image: Image.Image, factor: float) -> Image.Image:
    return ImageEnhance.Contrast(image).enhance(float(factor))


def _jpeg(image: Image.Image, quality: float) -> Image.Image:
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=int(quality))
    buffer.seek(0)
    return Image.open(buffer).convert("RGB")


def _center_occlusion(image: Image.Image, area_ratio: float) -> Image.Image:
    image = image.copy()
    width, height = image.size
    side = (float(area_ratio) ** 0.5)
    occ_w = int(round(width * side))
    occ_h = int(round(height * side))
    left = max(0, (width - occ_w) // 2)
    top = max(0, (height - occ_h) // 2)
    right = min(width, left + occ_w)
    bottom = min(height, top + occ_h)
    fill = tuple(int(v) for v in ImageEnhance.Color(image).enhance(0).resize((1, 1)).getpixel((0, 0)))
    ImageDraw.Draw(image).rectangle([left, top, right, bottom], fill=fill)
    return image


CORRUPTIONS: Dict[str, CorruptionSpec] = {
    "gaussian_blur": CorruptionSpec(
        name="gaussian_blur",
        severity_values={1: 0.5, 2: 1.0, 3: 1.5, 4: 2.0, 5: 3.0},
        apply=_gaussian_blur,
    ),
    "brightness_down": CorruptionSpec(
        name="brightness_down",
        severity_values={1: 0.85, 2: 0.70, 3: 0.55, 4: 0.40, 5: 0.25},
        apply=_brightness_down,
    ),
    "contrast_down": CorruptionSpec(
        name="contrast_down",
        severity_values={1: 0.85, 2: 0.70, 3: 0.55, 4: 0.40, 5: 0.25},
        apply=_contrast_down,
    ),
    "jpeg": CorruptionSpec(
        name="jpeg",
        severity_values={1: 70, 2: 50, 3: 35, 4: 20, 5: 10},
        apply=_jpeg,
    ),
    "center_occlusion": CorruptionSpec(
        name="center_occlusion",
        severity_values={1: 0.05, 2: 0.10, 3: 0.15, 4: 0.20, 5: 0.30},
        apply=_center_occlusion,
    ),
}


class OODCorruption:
    def __init__(self, name: str, severity: int):
        if name == "clean":
            if int(severity) != 0:
                raise ValueError("clean corruption requires severity=0")
            self.name = name
            self.severity = 0
            self.value = None
            self.spec = None
            return

        if name not in CORRUPTIONS:
            choices = ", ".join(["clean", *sorted(CORRUPTIONS.keys())])
            raise ValueError(f"Unknown corruption={name!r}. Choices: {choices}")
        severity = _validate_severity(severity)
        self.name = name
        self.severity = severity
        self.spec = CORRUPTIONS[name]
        self.value = self.spec.severity_values[severity]

    def __call__(self, image: Image.Image) -> Image.Image:
        if self.name == "clean":
            return image
        return self.spec.apply(image, self.value)


def parse_csv_list(value: str) -> List[str]:
    return [part.strip() for part in str(value).split(",") if part.strip()]


def parse_severities(value: str) -> List[int]:
    return [int(part.strip()) for part in str(value).split(",") if part.strip()]


def iter_corruption_grid(corruptions: Iterable[str], severities: Iterable[int]):
    for corruption in corruptions:
        if corruption == "clean":
            yield corruption, 0
            continue
        for severity in severities:
            yield corruption, int(severity)
