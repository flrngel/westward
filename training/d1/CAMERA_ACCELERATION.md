# Faster local camera passes on Apple Silicon

Leave the default OpenCV engine selected to continue an existing drive. To start a fresh accelerated pair, the session supervisor supplies the optional ONNX reader through uv. For the standalone recorder and camera checks, use `uv run --with onnx==1.23.2` in the recorder environment. Set all three variables before launching Python.

```sh
export WESTWARD_CAMERA_ENGINE=mlx-fp32
export MLX_ENABLE_TF32=0
export MLX_CONV_WINOGRAD=0
```

MLX consumes the exact pinned YOLOX graph and its original weights. The two windshield boards and the six-camera mosaic run together, with the same crops, cutoffs, classes and suppression. Eight concurrent ONNX Runtime calls share a single road segmentation model. They still quantize each camera independently. Every camera must finish before the same exposure reaches the tracker. The recorder logs the alternate engine and rejects mixed restarts. Use both arms of an experiment on the same runtime. Even subpixel input changes can change a later closed-loop decision.

Run check_camera_acceleration.py on a development movie without these variables to produce the CPU JSON, once with them for the MLX JSON, then with --compare CPU.json MLX.json. Comparing 40 exposures sampled at 55-second intervals from seed 11003 yielded all 712 post-NMS boxes with the same classes and byte-identical segmentation. Maximum box coordinate difference was 0.000275 pixel and maximum confidence difference was 0.00000513. After the first exposure the median detection plus segmentation interval was 347 ms on CPU and 86 ms with MLX. This excludes rendering, tracking, D1 and recording. Reduced precision was rejected because it moved 14 raw detections across the score cutoff on this sample.
