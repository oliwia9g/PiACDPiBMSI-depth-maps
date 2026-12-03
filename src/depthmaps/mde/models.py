"""Monokularna estymacja głębi (MDE) modelami ONNX.

Każdy model:
  1. wycina ROI (bez czarnych brzegów po rektyfikacji),
  2. wykonuje preprocessing właściwy dla sieci (zgodny z repozytoriami prowadzącego),
  3. zwraca mapę głębi [m] w rozdzielczości pełnego zdjęcia (0 poza ROI).

Modele UniDepth i Depth Pro same szacują ogniskową kamery. Jeśli ta ogniskowa jest błędna,
skala głębi jest błędna proporcjonalnie (głębia ∝ f). Dlatego zwracamy też wariant
„_f” przeskalowany znaną ogniskową z kalibracji: d_f = d · f_kalibracja / f_sieci.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from ..geometry import Camera

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


@dataclass
class MdeResult:
    depth: np.ndarray                   # [H, W] float32, metry
    runtime_s: float                    # czas samej inferencji
    focal_pred: float | None = None     # ogniskowa oszacowana przez sieć (w pikselach zdjęcia)
    extra: dict[str, np.ndarray] = field(default_factory=dict)  # dodatkowe warianty, np. "_f"


def _imagenet_input(rgb: np.ndarray, h: int, w: int, interp=cv2.INTER_CUBIC) -> np.ndarray:
    x = cv2.resize(rgb, (w, h), interpolation=interp).astype(np.float32) / 255.0
    x = (x - IMAGENET_MEAN) / IMAGENET_STD
    return np.ascontiguousarray(x.transpose(2, 0, 1)[None], dtype=np.float32)


class MdeModel:
    name = "base"

    def __init__(self, model_path: Path, camera: Camera, roi: tuple[slice, slice],
                 providers: list[str] | None = None, **kwargs):
        import onnxruntime as ort  # import leniwy: testy jednostkowe nie wymagają onnxruntime

        self.camera = camera
        self.roi = roi
        self.session = ort.InferenceSession(str(model_path), providers=providers or ["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name

    # --- do nadpisania ---
    def _predict_crop(self, crop: np.ndarray) -> tuple[np.ndarray, float | None]:
        """Zwraca (głębia w rozdzielczości wejścia sieci lub wycinka, ogniskowa sieci w px wycinka)."""
        raise NotImplementedError

    # --- wspólne ---
    def predict(self, rgb: np.ndarray) -> MdeResult:
        crop = rgb[self.roi]
        ch, cw = crop.shape[:2]
        t0 = time.perf_counter()
        depth_crop, focal_pred = self._predict_crop(crop)
        runtime = time.perf_counter() - t0
        depth_crop = cv2.resize(depth_crop.astype(np.float32), (cw, ch), interpolation=cv2.INTER_LINEAR)

        depth = np.zeros(rgb.shape[:2], dtype=np.float32)
        depth[self.roi] = depth_crop
        depth[~np.isfinite(depth)] = 0.0
        result = MdeResult(depth=depth, runtime_s=runtime, focal_pred=focal_pred)
        if focal_pred:
            f_true = self.camera.fx if isinstance(self, DepthPro) else np.sqrt(self.camera.fx * self.camera.fy)
            result.extra["_f"] = depth * np.float32(f_true / focal_pred)
        return result


class UniDepth(MdeModel):
    """UniDepth v2: wejście 462x616 (ImageNet), wyjście pts_3d (kanał 2 = Z) i macierz K."""

    name = "unidepth"
    H, W = 462, 616

    def _predict_crop(self, crop):
        ch, cw = crop.shape[:2]
        pts, _conf, K = self.session.run(None, {self.input_name: _imagenet_input(crop, self.H, self.W)})
        depth = pts[0, 2]
        K = np.asarray(K).reshape(-1, 3, 3)[0]
        # ogniskowa sieci przeliczona do pikseli wycinka (średnia geometryczna fx, fy)
        fx = K[0, 0] * cw / self.W
        fy = K[1, 1] * ch / self.H
        return depth, float(np.sqrt(fx * fy))


class DepthAnythingV2(MdeModel):
    """Depth Anything V2 (wersja metric indoor): wejście 518x518 (ImageNet), wyjście głębia [m]."""

    name = "depth_anything"
    H = W = 518

    def _predict_crop(self, crop):
        out = self.session.run(None, {self.input_name: _imagenet_input(crop, self.H, self.W)})[0]
        return np.squeeze(out), None


class DepthPro(MdeModel):
    """Apple Depth Pro (fp16): wejście kwadratowe, normalizacja do [-1, 1]; zwraca też ogniskową."""

    name = "depth_pro"

    def __init__(self, *args, input_size: int = 1024, **kwargs):
        super().__init__(*args, **kwargs)
        self.size = int(input_size)

    def _predict_crop(self, crop):
        ch, cw = crop.shape[:2]
        x = cv2.resize(crop, (self.size, self.size), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
        x = (x - 0.5) / 0.5
        x = np.ascontiguousarray(x.transpose(2, 0, 1)[None], dtype=np.float32)
        depth, focal = self.session.run(None, {self.input_name: x})
        # Depth Pro: głębia ∝ f_px / W, gdzie f_px wynika z POZIOMEGO pola widzenia obrazu wejściowego
        # (size x size). Obraz był skalowany niejednorodnie (sx != sy), więc ogniskową sieci
        # przeliczamy do pikseli wycinka skalą poziomą i porównujemy z fx z kalibracji.
        f_in = float(np.ravel(focal)[0])
        sx = self.size / cw
        return np.squeeze(depth), f_in / sx


class Metric3D(MdeModel):
    """Metric3D v2 ConvNeXt-Large: wejście 544x1216 z paddingiem, głębia w „przestrzeni kanonicznej”
    (ogniskowa 1000 px) — trzeba ją przeskalować przez rzeczywistą ogniskową."""

    name = "metric3d"
    H, W = 544, 1216
    PAD_VALUE = (123.675, 116.28, 103.53)
    CANONICAL_FOCAL = 1000.0

    def _predict_crop(self, crop):
        h, w = crop.shape[:2]
        scale = min(self.H / h, self.W / w)
        rgb = cv2.resize(crop, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_LINEAR)
        rh, rw = rgb.shape[:2]
        ph, pw = self.H - rh, self.W - rw
        top, left = ph // 2, pw // 2
        rgb = cv2.copyMakeBorder(rgb, top, ph - top, left, pw - left, cv2.BORDER_CONSTANT, value=self.PAD_VALUE)
        x = np.ascontiguousarray(rgb.transpose(2, 0, 1)[None], dtype=np.float32)
        out = np.squeeze(self.session.run(None, {self.input_name: x})[0])
        out = out[top:top + rh, left:left + rw]
        f_scaled = np.sqrt(self.camera.fx * self.camera.fy) * scale
        return out * (f_scaled / self.CANONICAL_FOCAL), None


MODEL_KINDS: dict[str, type[MdeModel]] = {
    "unidepth": UniDepth,
    "depth_anything": DepthAnythingV2,
    "depth_pro": DepthPro,
    "metric3d": Metric3D,
}


def build_model(kind: str, model_path: Path, camera: Camera, roi, providers=None, **kwargs) -> MdeModel:
    try:
        cls = MODEL_KINDS[kind]
    except KeyError as e:
        raise ValueError(f"Nieznany typ modelu: {kind}. Dostępne: {list(MODEL_KINDS)}") from e
    return cls(model_path, camera, roi, providers=providers, **kwargs)
