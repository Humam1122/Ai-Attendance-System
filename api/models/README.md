# Face models

Download the two ONNX files with this command from the project root:

```powershell
py -3.11 scripts/download_models.py --output api/models
```

Or download them manually from the official OpenCV Zoo:

- YuNet: https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet
- SFace: https://github.com/opencv/opencv_zoo/tree/main/models/face_recognition_sface

The expected filenames are:

- `face_detection_yunet_2023mar.onnx`
- `face_recognition_sface_2021dec.onnx`

The `.onnx` files are intentionally ignored by Git. Use the downloader script because `raw.githubusercontent.com` can return Git LFS pointer text instead of the model binary. YuNet is MIT-licensed; SFace is Apache-2.0-licensed. See the linked model directories for their licenses.
