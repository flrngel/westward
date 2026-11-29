# Westward Driving Lab

포틀랜드 도심과 비버튼 사이를 직접 운전하거나 차량 카메라로 AI 운전을 실험하는 웹 기반 3D 시뮬레이터입니다.

## 실행

Node.js 22.12 이상과 WebGL 2를 지원하는 브라우저에서 실행합니다.

```sh
npm ci
npm run build
npm start
```

터미널에 출력되는 **Operator** 링크로 운전석을 엽니다. 이 링크는 로컬 조작자 권한을 부여합니다. 기본 조작자 포트는 4173, 드라이버 API 포트는 4174입니다. 웹 UI만 개발할 때는 `npm run dev`를 사용합니다.

**WASD / 방향키**로 가속·조향·제동합니다. Space는 브레이크, Q/E는 방향지시등, V는 차량 카메라와 관찰자 전환, B는 북쪽이 위인 수직 조감도입니다. 정차 시 P/R/N/1 또는 콘솔의 기어 버튼으로 기어를 바꿉니다. 아래 카메라를 클릭하면 해당 영상이 커집니다. 경로 패널에서 Burnside Bridge, Pearl, Slabtown, Pioneer Square, Downtown Beaverton을 출발지 또는 목적지로 선택할 수 있습니다.

## 지도와 주행

- OSM 도로 연결과 일방통행으로 경로를 계산합니다. 속도·조향·가감속은 미터/초 기반 60Hz 고정 시간 간격으로 계산합니다. 차량은 운동학적 자전거 모델, 단일 페달 감속, 후진, 경사, 젖은 도로의 제동 차이를 지원합니다.
- Studio는 오리건 항공사진, 창문·상점·교량 구조, 고해상도 그림자와 긴 시야거리를 사용합니다. Atlas는 단순한 재질과 축소된 장면으로 같은 도로와 차량 상태를 표시합니다. 맑음·비·해질녘과 교통량을 변경할 수 있습니다.
- NPC는 차량별 속도·차선·회전 선택, 대기열, 신호·정지표지 반응과 양보 규칙으로 움직입니다. 보행자와 자전거가 주변 도로에 등장합니다. 충돌 시 자차는 정지합니다. AI와 수동 운전은 같은 제어 경로를 사용합니다.
- 레거시 Model 3의 전방 3대, B필러 2대, 펜더 2대, 후방 1대를 기준으로 합니다. 차량 좌표, yaw/pitch, 수평 화각은 `src/rig.js`에서 보정할 수 있습니다. 광학 왜곡, 제작사 개별 보정값, 실제 FSD 동작 및 타이어·충돌 변형은 재현 범위 밖입니다. 건물 외벽·조형물은 실제 위치 기반으로 모델링한 근사치입니다. OSM 회전금지 관계, 전차 운행 시간표, 공사·실시간 도로 상태는 반영하지 않습니다. [Tesla 카메라 배치](https://www.tesla.com/ownersmanual/2017_2023_model3/en_us/GUID-682FF4A7-D083-4C95-925A-5EE3752F4865.html) · [지도·항공영상 출처](public/data/SOURCES.md)

## 카메라 전용 드라이버

**AI 연결 → AI · 카메라 전용 → 적용**을 선택합니다. 운영자 화면을 열어 둔 동안 시뮬레이션과 렌더링이 진행됩니다. 드라이버는 조작자 브라우저·파일시스템에 접근할 수 없는 프로세스나 컨테이너에 두고 드라이버 URL과 전용 토큰만 제공합니다. HTTP 접속에는 `Authorization: Bearer <driver token>`이 필요합니다. 원격 격리 환경에 연결할 때는 에이전트 포트만 전달합니다. 기본 리스너는 루프백입니다.

| 메서드 | 경로 | 결과 |
| --- | --- | --- |
| GET | `/v1/cameras` | 센서 ID, 차량 기준 장착값, 수평 화각 |
| GET | `/v1/observation` | 동일 틱의 640×360 JPEG 8장, 프레임 번호와 시뮬레이션 시각 |
| GET | `/v1/observation?cameras=front-main,rear` | 지정한 차량 카메라만 반환 |
| GET | `/v1/telemetry` | 선택적으로 읽는 자차 속도·조향·페달·기어·주행거리 |
| POST | `/v1/control` | `{"throttle":0.2,"brake":0,"steer":-0.1,"gear":"D","holdMs":800}` |

조향은 −1(왼쪽)부터 +1(오른쪽), 페달은 0–1입니다. 선택 입력인 방향지시등은 `off|left|right|hazard`입니다. 명령은 기본 800ms, 최대 2초 동안 유효하며, 만료되면 제동합니다. 관측은 속도·지도·NPC 목록·조감도를 포함하지 않습니다. 조향 명령 사이에 실시간으로 세계가 진행되며 렌더러가 일시정지하면 제어를 거부합니다.

AI 연결 창에서 토큰을 복사해 `WESTWARD_AGENT_TOKEN` 환경 변수에 설정합니다. 아래 예제는 8장 저장과 제동 명령을 실행합니다.

```sh
python3 examples/driver.py --output /tmp/westward-frames
```

호스팅된 웹 버전에서도 **AI 연결 → 정책 파일**에서 JavaScript Worker를 올릴 수 있습니다. 별도 출처의 샌드박스에서 실행되며 네트워크 연결은 차단됩니다. `self.onmessage`로 `{frame,time,cameras}`를 받고 `self.postMessage({steer,throttle,brake})`로 응답합니다. [브라우저 정책 예제](public/brake-policy.js)

## 개별 NPC 제어

운영자 전용 포트에서 `GET /operator/actors`로 현재 활성 개체의 ID·속도·신호를 읽습니다. 이어 `POST /operator/intent`로 `{"id":"npc-7","pace":0.6,"turn":"right","seconds":4}`를 전달합니다. 요청은 운영자 쿠키 또는 운영자 Bearer 토큰으로 인증합니다. 자체 LLM 서비스는 이 경로에서 특정 개체에 의도를 전달할 수 있습니다. 시뮬레이터 내부에서는 `sim.setActorPolicy(id, async state => intent)`도 지원합니다. 만료 후 기본 행동으로 돌아갑니다. 세션을 다시 시작하면 개체 ID가 새로 배정됩니다. 모델 공급자 연결이나 모델 가중치는 포함되어 있지 않습니다.
