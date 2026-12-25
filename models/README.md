# 可选视觉模型

下载后将权重放在本目录并核对 SHA256。无需修改代码。使用前请查看上游的使用和分发条款。

| 功能 | 本地文件名 | 上游来源 | SHA256 |
|---|---|---|---|
| 人脸检测、人物优先和辅助筛片 | yunet_face.onnx | [OpenCV Zoo YuNet 2023Mar](https://github.com/opencv/opencv_zoo/blob/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx) | 8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4 |
| 主体分割 | u2netp.onnx | [rembg U²-Netp](https://github.com/danielgatis/rembg/releases/download/v0.0.0/u2netp.onnx) | 309c8469258dda742793dce0ebea8e6dd393174f89934733ecc8b14c76f4ddd8 |

缺少模型时人脸检测不可用，筛片与分割使用传统图像处理方法。程序不会联网下载权重。
