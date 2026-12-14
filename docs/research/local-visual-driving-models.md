# Small visual driving models for Apple Silicon

**Model selection note, November 29, 2026.** We chose Liquid AI's official 4-bit MLX build of **d1-2B** for the first Westward camera driver. The 1.35 GB checkpoint ran locally on an M5 Max and answered two questions about a simulator frame in one call. **NVIDIA Alpamayo 2 Edge** was the second candidate for a driver that predicts its own trajectory. This note preserves the initial single-image experiment and its proposed driving test. The project README covers the subsequent closed-loop drive. [d1-2B checkpoint](https://huggingface.co/LiquidAI/d1-2B-MLX-4bit) · [Alpamayo 2 Edge](https://huggingface.co/nvidia/Alpamayo2-Edge) · [Closed-loop results](../../README.md#what-the-nike-run-demonstrated)

## Candidate models

| | d1-2B | Alpamayo 2 Edge |
| --- | --- | --- |
| Release and size | LFM3 family, released October 27. 1.92 billion parameters. Official 4-bit MLX weights occupy 1.35 GB. | Driving model released in November. 2.65 billion parameters. A community 4-bit MLX checkpoint released November 24 occupies 2.20 GB. |
| Input and output | Takes an image and predefined questions, then returns probabilities for the choices. The application can define actions such as stop, slow or proceed. | The standard driving input contains 22 images from six cameras, 20 past ego poses and a navigation instruction. The model predicts ego position and orientation at 0.1-second intervals over 6.4 seconds. |
| Published evidence | The independent Decision Index Vision leaderboard scored the original model at 57.91 overall and 51.38 on private questions. These scores measure general visual decisions. | NVIDIA evaluated the model on 875 AlpaSim scenarios. It averaged 15.15 km per at-fault incident, counting road departures and at-fault collisions. |
| Mac evidence | In the experiment below, two questions on one JPEG took 42.0 ms after warm-up and 37.6 ms on its mirror image. | A community MLX port reported up to 2.5 Hz with Core ML acceleration. A separate M5 Pro test using synthetic inputs and PyTorch MPS reported a median of 6.17 s for inference and one trajectory. The runtimes and inputs differed. |

The publishers describe the model interfaces and evaluations. The Mac port and M5 Pro benchmark document their own hardware and measurement conditions. [Liquid AI release](https://www.liquid.ai/blog/lfm3) · [Decision Index Vision leaderboard](https://huggingface.co/datasets/multimodalart/decision-index-vision-leaderboard) · [NVIDIA model card](https://huggingface.co/nvidia/Alpamayo2-Edge) · [Community MLX port](https://huggingface.co/Safman/Alpamayo2-Edge-MLX-q4) · [M5 Pro benchmark data](https://huggingface.co/datasets/pratikgx/alpamayo2-edge-m5-pro-mac-mini-bench)

### Why we chose d1-2B

TypeSafe's Jev accepts images and questions and returns choices, scores or yes/no answers with probabilities in a single call. d1-2B supports that pattern locally, so a controller can ask about a lane and an obstacle together without waiting for generated prose. In the publisher's quantization comparison, the official 4-bit model changed three of 52 answers relative to the original, with a maximum individual probability difference of 0.25. A stopping threshold therefore needs calibration on driving scenes. [Jev image inputs and decision format](https://vercel.com/changelog/typesafe-ais-jev-1-14-is-now-available-on-ai-gateway) · [d1-2B quantization comparison](https://huggingface.co/LiquidAI/d1-2B-MLX-4bit)

The official 8-bit MLX build of d1-omni-600M is smaller at 0.73 GB. On the publisher's matched BLINK visual questions, the 600M model scored 37.7 and d1-2B scored 66.2. November's Valen-Decision 1.5 2B scored higher overall on the independent leaderboard (59.60 versus 57.91) and lower on the private questions (48.38 versus 51.38). Checkpoint size and a verified local image inference path informed the initial choice. [600M checkpoint](https://huggingface.co/LiquidAI/d1-omni-600M-MLX-8bit) · [Matched BLINK comparison](https://huggingface.co/LiquidAI/d1-2B) · [Visual leaderboard](https://huggingface.co/datasets/multimodalart/decision-index-vision-leaderboard)

The November 10 release of **RSI-Jev v7.0-VL 3B** also supports the Jev interface and Apple Silicon. The image encoder and weights occupy about 1.91 GB. The author reported agreement with the original precision on all 20 image questions tested on an M2 Max. That experiment measured answer preservation under quantization. Driving accuracy would require independently labeled scenes. [RSI-Jev Mac measurements and download sizes](https://github.com/Shanghua-Gao/RSI-Jev/blob/main/docs/mac.md) · [4-bit vision checkpoint](https://huggingface.co/shgao/rsi-jev-v7.0-vl-3b-mlx-4bit)

## Local image experiment

The test machine was an M5 Max with a 40-core GPU, 128 GB of unified memory and macOS 27.0.1. We launched simulator commit `fe047cf` on a separate port, captured one 640×360 JPEG from the driver's `front-main` camera, then closed the browser. Inference used local weights in Hugging Face offline mode with MLX 0.32.5, mlx-vlm 0.8.1 and model revision `afeb4a3141bf`. Model loading took 0.52 s, the first image response after loading took 1.79 s and MLX reported 1.98 GB peak memory during the experiment.

| Two questions in one request | Original image | Horizontally flipped image |
| --- | ---: | ---: |
| Which side has the sidewalk with the nearest railing? | Right, 95.3% | Left, 98.0% |
| Is a vehicle visible on the road ahead? | Yes, 89.4% | Yes, 97.3% |
| Warm elapsed time from JPEG decoding to both answers | 42.0 ms | 37.6 ms |

The original scene shows a sidewalk railing on the right and a vehicle ahead. Mirroring the image should change the side of the railing while preserving the presence of the vehicle. Both answers followed that expectation. We timed each input once after warm-up, excluding rendering, the HTTP round trip and control application. Steering accuracy, sustained driving frequency and collision-free completion need closed-loop measurements. Research on driving VLMs also shows why answer accuracy alone gives limited evidence that the model used the road image. [Visual grounding in driving scenes](https://arxiv.org/abs/2611.19184) · [Evaluation of multimodal decision models](https://arxiv.org/abs/2611.28924)

## Proposed first driving test

The external camera API lets the driver request specific views. Steering, throttle and brake commands expire after 800 ms by default, at which point the vehicle brakes. The initial design called for warming up d1-2B before departure, asking it about lane position and slowing for a lead vehicle, and using a separate controller to translate the answers into steering and pedal commands. Destination driving requires an additional navigation input because the camera API supplies neither a destination nor planned turns. Alpamayo's standard input also requires synchronized camera and ego-pose history. [Simulator camera interface](../../README.md#camera-only-ai-driver) · [Alpamayo input contract](https://github.com/NVlabs/alpamayo2-edge)

The proposed first milestone was to stay in lane for 50 m on a straight road at or below 15 km/h (9.3 mph), then stop before striking a stationary lead car. The target was at most 200 ms from observation request to command acceptance (5 Hz). At 15 km/h the vehicle travels about 0.83 m in that interval. The image experiment established visual discrimination and local inference latency. This milestone was a proposal at the time of the note.
