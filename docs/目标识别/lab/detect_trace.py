"""第 12 课。用本地 YOLOv8n 权重核对一次检测。"""
from pathlib import Path
import sys
import cv2
import numpy as np
import torch
import ultralytics
from ultralytics import YOLO
from ultralytics.utils import ASSETS
from ultralytics.utils.ops import non_max_suppression, scale_boxes


def run(weights, image):
    model = YOLO(weights)
    original = cv2.imread(str(image))
    if original is None:
        raise FileNotFoundError(image)
    record = {}
    # 记录一次正式推理的输入和输出。预热时的记录会被最后一次覆盖。
    def observe(module, args, output):
        record['input'] = args[0].detach().clone()
        record['decoded'] = output[0].detach().clone()
        record['raw'] = [s.detach().clone() for s in output[1]]

    def first(module, args, output):
        record['first'] = output.detach().clone()

    # 先完成融合与初始化，再给实际执行的模型装观察器。
    options = dict(imgsz=640, rect=False, device="cpu", conf=0.25, iou=0.7, verbose=False)
    model.predict(original, **options)
    net = model.predictor.model.model
    handles = [net.register_forward_hook(observe),
               net.model[0].register_forward_hook(first)]
    try:
        result = model.predict(original, **options)[0]
    finally:
        for h in handles:
            h.remove()

    x = record["input"]
    raw = record["raw"]
    pred = record["decoded"]
    print("versions", ultralytics.__version__, torch.__version__)
    print("image", original.shape, "input", tuple(x.shape), "first", tuple(record["first"].shape))
    print("raw", [tuple(z.shape) for z in raw], "decoded", tuple(pred.shape))
    assert x.shape == (1, 3, 640, 640)
    assert [tuple(z.shape) for z in raw] == [(1, 144, n, n) for n in (80, 40, 20)]
    assert pred.shape == (1, 84, 8400)
    # 类别通道经过 sigmoid，展开位置的顺序保持不变。
    scores = torch.cat([z[:, 64:].flatten(2) for z in raw], 2).sigmoid()
    torch.testing.assert_close(scores, pred[:, 4:])
    filtered = non_max_suppression(pred.clone(), conf_thres=0.25, iou_thres=0.7)[0]
    print("over threshold", int((scores.amax(1) > 0.25).sum()), "after NMS", len(filtered))
    canvas = filtered.clone()
    scale_boxes(x.shape[2:], filtered[:, :4], original.shape)
    torch.testing.assert_close(filtered, result.boxes.data)
    for box, row in zip(canvas, filtered):
        print(result.names[int(row[5])], round(float(row[4]), 3),
              box[:4].round().int().tolist(), "->", row[:4].round().int().tolist())
    print("matched", len(filtered))


if __name__ == "__main__":
    torch.set_num_threads(1)
    run(sys.argv[1] if len(sys.argv) > 1 else "yolov8n.pt",
        Path(sys.argv[2]) if len(sys.argv) > 2 else ASSETS / "bus.jpg")
