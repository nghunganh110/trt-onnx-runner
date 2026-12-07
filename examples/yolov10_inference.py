"""YOLOv10 object detection example powered by trt-onnx-runner."""

from __future__ import annotations

import time

import cv2
import numpy as np

from trt_onnx_runner import ProviderConfig, TRTSession


class YOLOv10Detector:
    """NMS-free YOLOv10 object detector running on ONNX Runtime / TensorRT."""

    def __init__(
        self,
        model_path: str,
        use_tensorrt: bool = True,
        fp16: bool = True,
        int8: bool = False,
        cache_dir: str = "./trt_cache",
        input_shape: tuple[int, int] = (640, 640),
    ) -> None:
        self.input_shape = input_shape
        cfg = ProviderConfig(
            use_tensorrt=use_tensorrt,
            use_cuda=True,
            fp16=fp16,
            int8=int8,
            workspace_size_gb=4.0,
            cache_dir=cache_dir,
            max_partition_iterations=1000,
            min_subgraph_size=1,
        )
        self.session = TRTSession(model_path, config=cfg)

    def preprocess(self, image: np.ndarray) -> tuple[np.ndarray, float, tuple[int, int]]:
        h, w = image.shape[:2]
        target_h, target_w = self.input_shape
        scale = min(target_w / w, target_h / h)
        new_w, new_h = int(w * scale), int(h * scale)

        resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        padded = np.full((target_h, target_w, 3), 114, dtype=np.uint8)
        padded[:new_h, :new_w] = resized

        image_rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        image_batch = np.expand_dims(np.transpose(image_rgb, (2, 0, 1)), axis=0)
        return image_batch, scale, (new_w, new_h)

    def postprocess(
        self, predictions: np.ndarray, scale: float, conf_threshold: float = 0.25
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        mask = predictions[0, :, 4] > conf_threshold
        filtered = predictions[0][mask]
        if len(filtered) == 0:
            return np.array([]), np.array([]), np.array([])

        boxes = filtered[:, :4] / scale
        boxes[:, 2] = boxes[:, 0] + boxes[:, 2]
        boxes[:, 3] = boxes[:, 1] + boxes[:, 3]
        scores = filtered[:, 4]
        class_ids = filtered[:, 5].astype(int)
        return boxes, scores, class_ids

    def detect(
        self, image: np.ndarray, conf_threshold: float = 0.25
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        input_tensor, scale, _ = self.preprocess(image)
        t0 = time.perf_counter()
        raw = self.session.run(input_tensor)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        preds = raw[0] if isinstance(raw, list) else raw
        boxes, scores, class_ids = self.postprocess(preds, scale, conf_threshold)
        print(f"Inference: {elapsed_ms:.2f} ms | Detections: {len(boxes)}")
        return boxes, scores, class_ids

    def visualize(
        self,
        image: np.ndarray,
        boxes: np.ndarray,
        scores: np.ndarray,
        class_ids: np.ndarray,
        class_names: list[str] | None = None,
    ) -> np.ndarray:
        result = image.copy()
        for box, score, cls_id in zip(boxes, scores, class_ids):
            x1, y1, x2, y2 = box.astype(int)
            cv2.rectangle(result, (x1, y1), (x2, y2), (0, 255, 0), 2)
            label = f"{class_names[cls_id] if class_names else cls_id}: {score:.2f}"
            cv2.putText(result, label, (x1, y1 - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        return result


if __name__ == "__main__":
    detector = YOLOv10Detector(model_path="yolov10n.onnx", use_tensorrt=True, fp16=True)
    img = cv2.imread("test.jpg")
    boxes, scores, class_ids = detector.detect(img, conf_threshold=0.3)
    cv2.imwrite("result.jpg", detector.visualize(img, boxes, scores, class_ids))
