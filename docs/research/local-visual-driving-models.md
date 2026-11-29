# Mac에서 돌릴 소형 시각 주행 모델

2026년 11월 29일 기준. Westward 시뮬레이터의 카메라 화면을 보고 주행을 판단하는 첫 모델로 **Liquid AI d1-2B의 공식 MLX 4비트판**을 추천한다. 가중치는 1.35 GB이고, 이 프로젝트의 전방 카메라 JPEG를 M5 Max에서 읽고 두 질문에 한 번에 답했다. 차량이 앞으로 갈 궤적까지 모델이 직접 예측해야 한다면 **NVIDIA Alpamayo 2 Edge**가 두 번째 후보이다. [d1-2B 배포본](https://huggingface.co/LiquidAI/d1-2B-MLX-4bit) · [Alpamayo 2 Edge](https://huggingface.co/nvidia/Alpamayo2-Edge)

## 두 모델이 맡을 수 있는 일

| | d1-2B | Alpamayo 2 Edge |
|---|---|---|
| 릴리스와 용량 | 10월 27일 공개된 LFM3 계열. 1.92B 파라미터, 공식 MLX 4비트 가중치 1.35 GB | 11월 공개된 주행 모델. 전체 2.65B 파라미터, 11월 24일 공개된 커뮤니티 MLX 4비트 가중치 2.20 GB |
| 입력과 출력 | 사진과 미리 정한 질문을 주면 선택지별 확률을 반환한다. 주행 앱에서 정지·감속·진행 같은 선택을 정의할 수 있다 | 표준 주행 입력은 카메라 6대의 이미지 22장, 차량의 과거 자세 20개, 길 안내 문장이다. 0.1초 간격으로 6.4초 앞까지의 차량 위치와 자세를 출력한다 |
| 성능 근거 | 독립 Decision Index Vision 종합 57.91, 비공개 문제 51.38. 원본 모델에 대한 일반 시각 판단 점수이다 | NVIDIA가 AlpaSim 875개 시나리오에서 평가했다. 모델에 책임이 있는 사고 1건당 평균 주행거리는 15.15 km였다. 이 지표에는 도로 이탈과 과실 충돌이 들어간다 |
| Mac 근거 | 아래 실험에서 예열 후 원본 42.0 ms, 반전본 37.6 ms. JPEG 한 장당 질문 두 개 | 커뮤니티 MLX 포트는 Core ML 가속 구성에서 최대 2.5 Hz를 보고했다. 별도의 M5 Pro 합성 입력 실험에서는 PyTorch MPS로 추론 과정과 경로 한 개를 얻는 데 중앙값 6.17초가 걸렸다. 실행 방식과 입력이 달라 직접 속도 비교는 어렵다 |

모델 입력과 평가는 연구팀 원문에서, Mac 포트 수치와 실험 조건은 측정자가 공개한 자료에서 확인했다. [Liquid AI 릴리스](https://www.liquid.ai/blog/lfm3) · [시각 판단 리더보드](https://huggingface.co/datasets/multimodalart/decision-index-vision-leaderboard) · [NVIDIA 모델 카드](https://huggingface.co/nvidia/Alpamayo2-Edge) · [MLX 4비트 포트](https://huggingface.co/Safman/Alpamayo2-Edge-MLX-q4) · [M5 Pro 측정 원자료](https://huggingface.co/datasets/pratikgx/alpamayo2-edge-m5-pro-mac-mini-bench)

### 왜 d1-2B인가

TypeSafe의 Jev는 이미지와 질문을 받고 한 번에 선택·점수·예/아니오를 확률과 함께 반환한다. d1-2B는 같은 방식으로 로컬에서 실행된다. 모델이 문장을 끝까지 생성할 때까지 기다릴 필요가 없고, 한 장에서 차선과 장애물을 함께 물을 수 있다. 공식 4비트판은 배포사 비교에서 원본과 52개 중 3개 답이 달라졌고, 개별 확률 차이는 최대 0.25였다. 정지 판단에 쓸 확률 기준은 시뮬레이터 장면으로 잡아야 한다. [Jev의 이미지 입력과 결정 형식](https://vercel.com/changelog/typesafe-ais-jev-1-14-is-now-available-on-ai-gateway) · [d1-2B 양자화 비교](https://huggingface.co/LiquidAI/d1-2B-MLX-4bit)

용량을 더 줄일 여지는 있다. 공식 d1-omni-600M MLX 8비트판은 0.73 GB다. 다만 배포사가 같은 문항으로 평가한 BLINK 시각 벤치마크에서 600M은 37.7점, d1-2B는 66.2점이었다. 반대로 11월의 Valen-Decision 1.5 2B는 독립 시각 리더보드 종합에서 d1-2B보다 높았지만(59.60 대 57.91), 비공개 문항에서는 낮았다(48.38 대 51.38). 첫 모델은 용량과 이 Mac에서 직접 확인한 이미지 실행 경로를 함께 고려해 골랐다. [600M 배포본](https://huggingface.co/LiquidAI/d1-omni-600M-MLX-8bit) · [동일 문항 비교](https://huggingface.co/LiquidAI/d1-2B) · [시각 리더보드](https://huggingface.co/datasets/multimodalart/decision-index-vision-leaderboard)

11월 10일의 **RSI-Jev v7.0-VL 3B**도 Jev 인터페이스와 Apple Silicon을 직접 지원한다. 이미지 인코더까지 약 1.91 GB다. 제작자가 M2 Max에서 확인한 이미지 20문항의 결과는 원본 정밀도와 모두 일치했다. 이는 양자화가 답을 보존했는지 확인한 실험으로, 별도 주행 정답과 대조한 정확도는 제공하지 않는다. [RSI-Jev Mac 실험과 배포 크기](https://github.com/Shanghua-Gao/RSI-Jev/blob/main/docs/mac.md) · [4비트 이미지 모델](https://huggingface.co/shgao/rsi-jev-v7.0-vl-3b-mlx-4bit)

## 이 Mac에서 확인한 범위

M5 Max 40코어 GPU, 통합 메모리 128 GB, macOS 27.0.1에서 시뮬레이터 커밋 `fe047cf`를 별도 포트로 띄웠다. 드라이버 API의 `front-main` 카메라로 원본 640×360 JPEG 한 장을 받아 브라우저를 종료했다. MLX 0.32.5, mlx-vlm 0.8.1, 모델 리비전 `afeb4a3141bf`를 사용했고, 추론은 로컬 가중치를 지정하고 Hugging Face 오프라인 모드에서 실행했다. 모델 로드 0.52초, 로드 후 첫 이미지 응답 1.79초, 실험 중 MLX가 기록한 피크 메모리는 1.98 GB였다.

| 같은 두 질문을 한 번에 입력 | 원본 | 같은 장면을 좌우 반전 |
|---|---:|---:|
| 가장 가까운 난간이 있는 보도는 어느 쪽인가? | 오른쪽 95.3% | 왼쪽 98.0% |
| 전방 도로에 차량이 보이는가? | 예 89.4% | 예 97.3% |
| 예열 후 JPEG 디코딩 시작부터 두 답이 반환될 때까지 | 42.0 ms | 37.6 ms |

화면에는 오른쪽 보도 난간과 전방 차량이 실제로 보인다. 반전해도 차량의 존재는 그대로이고 난간 방향만 바뀌어야 한다. 두 응답 모두 이 조건에 맞았다. 예열 측정은 각 입력 1회이며 렌더링·HTTP 왕복·제어 적용은 제외했다. 이 결과에서 조향 정확도, 지속 주행 빈도, 무충돌 주행률을 추정할 수는 없다. 최근 주행 VLM 연구도 정답률만 보면 모델이 도로 화면을 실제로 이용했는지 구별하기 어렵다는 점을 보여 준다. [주행 장면 시각 근거 평가 연구](https://arxiv.org/abs/2611.19184) · [멀티모달 결정 모델 평가 연구](https://arxiv.org/abs/2611.28924)

## 첫 주행에 필요한 성능

현재 외부 드라이버는 원하는 카메라만 요청할 수 있고, 조향·가속·브레이크 명령은 기본 800 ms 뒤 만료되면 제동한다. d1-2B로 시작하면 전방 카메라에서 차선 중심이 어느 쪽인지와 앞차 때문에 감속해야 하는지를 판단하고, 별도 제어기가 이를 부드러운 조향과 페달 값으로 바꾼다. 모델은 첫 출발 전에 예열한다. 카메라 API는 목적지나 예정 회전을 전달하지 않으므로 목적지 주행에는 별도 길 안내 입력이 필요하다. Alpamayo의 표준 입력을 쓰려면 길 안내 외에도 여러 시점의 카메라 영상과 차량 자세 이력을 맞춰야 한다. [시뮬레이터 인터페이스](../../README.md#camera-only-ai-driver) · [Alpamayo 입력 계약](https://github.com/NVlabs/alpamayo2-edge)

**제안하는 첫 합격선**은 같은 시뮬레이터에서 시속 15 km 이하로 직선 50 m를 차선 안에서 주행하고, 정차한 앞차와 충돌하기 전에 멈추는 것이다. 관측 요청부터 명령 수락까지 200 ms 이내(5 Hz)를 목표로 삼는다. 시속 15 km에서 200 ms 동안 약 0.83 m를 이동하므로, 기본 명령 만료 시간보다 짧게 반응하는지 실제 거리와 함께 확인할 수 있다. 이번 실험에서 확인한 항목은 화면 인식과 로컬 추론 지연까지다.
