"""SAM 2 image segmentation example powered by trt-onnx-runner."""

from __future__ import annotations

import time

import cv2
import numpy as np

from trt_onnx_runner import ProviderConfig, TRTSession


class SAM2Segmenter:
    """Two-stage SAM 2 encoder/decoder pipeline using ONNX Runtime / TensorRT."""

    def __init__(
        self,
        encoder_path: str,
        decoder_path: str,
        use_tensorrt: bool = True,
        fp16: bool = True,
        cache_dir: str = "./trt_sam2_cache",
        image_size: int = 1024,
    ) -> None:
        cfg = ProviderConfig(
            use_tensorrt=use_tensorrt,
            use_cuda=True,
            fp16=fp16,
            workspace_size_gb=6.0,
            cache_dir=cache_dir,
        )
        self.encoder = TRTSession(encoder_path, config=cfg)
        self.decoder = TRTSession(decoder_path, config=cfg)
        self.image_size = image_size

    def preprocess_image(self, image: np.ndarray) -> np.ndarray:
        h, w = image.shape[:2]
        scale = self.image_size / max(h, w)
        new_h, new_w = int(h * scale), int(w * scale)
        resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

        padded = np.zeros((self.image_size, self.image_size, 3), dtype=np.float32)
        padded[:new_h, :new_w] = resized

        mean = np.array([123.675, 116.28, 103.53], dtype=np.float32)
        std = np.array([58.395, 57.12, 57.375], dtype=np.float32)
        chw = np.transpose((padded - mean) / std, (2, 0, 1))
        return np.expand_dims(chw, axis=0).astype(np.float32)

    def encode_image(self, image: np.ndarray) -> np.ndarray:
        tensor = self.preprocess_image(image)
        t0 = time.perf_counter()
        out = self.encoder.run(tensor)
        print(f"Image encoding: {(time.perf_counter() - t0) * 1000:.2f} ms")
        return out[0] if isinstance(out, list) else out

    def segment_with_points(
        self,
        image_embeddings: np.ndarray,
        points: np.ndarray,
        labels: np.ndarray,
        original_size: tuple[int, int],
    ) -> tuple[np.ndarray, np.ndarray]:
        h, w = original_size
        scale = self.image_size / max(h, w)
        outputs = self.decoder.run(
            {
                "image_embeddings": image_embeddings,
                "point_coords": np.expand_dims(points * scale, axis=0).astype(np.float32),
                "point_labels": np.expand_dims(labels, axis=0).astype(np.float32),
            }
        )
        assert isinstance(outputs, list)
        return outputs[0], outputs[1]

    def segment_with_box(
        self, image_embeddings: np.ndarray, box: np.ndarray, original_size: tuple[int, int]
    ) -> tuple[np.ndarray, np.ndarray]:
        x1, y1, x2, y2 = box
        points = np.array([[x1, y1], [x2, y2]], dtype=np.float32)
        labels = np.array([2, 3], dtype=np.float32)
        return self.segment_with_points(image_embeddings, points, labels, original_size)

    @staticmethod
    def visualize_mask(
        image: np.ndarray,
        mask: np.ndarray,
        color: tuple[int, int, int] = (0, 255, 0),
        alpha: float = 0.5,
    ) -> np.ndarray:
        h, w = image.shape[:2]
        mask_resized = cv2.resize(mask.squeeze(), (w, h), interpolation=cv2.INTER_LINEAR)
        colored_mask = np.zeros_like(image)
        colored_mask[mask_resized > 0.5] = color
        return cv2.addWeighted(image, 1.0, colored_mask, alpha, 0.0)


if __name__ == "__main__":
    seg = SAM2Segmenter("models/sam2_encoder.onnx", "models/sam2_decoder.onnx")
    img = cv2.imread("test.jpg")
    h, w = img.shape[:2]
    emb = seg.encode_image(img)
    masks, scores = seg.segment_with_points(
        emb, np.array([[w // 2, h // 2]], dtype=np.float32), np.array([1], dtype=np.float32), (h, w)
    )
    best = masks[0, int(np.argmax(scores[0]))]
    cv2.imwrite("result_point.jpg", seg.visualize_mask(img, best))
