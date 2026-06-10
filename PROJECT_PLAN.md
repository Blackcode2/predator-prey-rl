# 다중 에이전트 적대적 공진화 프로젝트 — 종합 계획서

> **딥러닝 개론 프로젝트**
> 작성일: 2026-05-30
> 진행 단계: Phase 1 baseline 학습 완료, 옵션 B(PyTorch 직접 구현) 진입 준비

---

## 1. 프로젝트 개요

### 주제
다중 에이전트 환경에서 딥러닝 아키텍처 및 최적화 기법이 적대적 공진화(Co-evolution)에 미치는 영향 분석

### 핵심 목표
사슴(피식자)과 호랑이(포식자)의 독립된 신경망이 서로 경쟁하며 학습하는 시스템을 구축하고, 딥러닝 기법(CNN vs MLP, Dropout, Learning Rate)에 따른 생태계 지표 변화를 정량적으로 검증한다.

### 개발 환경
- **시뮬레이션**: Unity 6 + ML-Agents 4.0.3 (C#)
- **학습 엔진**: Python 3.10 + PyTorch 2.2.2 + mlagents 1.1.0
- **모니터링**: TensorBoard

---

## 2. 현재 환경 구성 (1, 2주차 완료)

### Unity 프로젝트
- 위치: `C:\dev\Unity\Predator-Prey\`
- 빌드: `C:\dev\Unity\Predator-Prey\Build\Predator-Prey.exe`

### 프리팹 (외부 에셋 ithappy Animals_FREE 기반)
- `Assets/ithappy/Animals_FREE/Prefabs/Deer_001.prefab`
- `Assets/ithappy/Animals_FREE/Prefabs/Tiger_001.prefab`

### 에이전트 컴포넌트 구성 (최종)
| 컴포넌트 | 설정 |
|---|---|
| Transform | — |
| Rigidbody | Freeze Position Y / Freeze Rotation X·Z (Constraints: 84) |
| CapsuleCollider | isTrigger: false |
| BehaviorParameters | Vector Obs Size=6, Continuous Actions=2, Behavior Type=Default |
| DecisionRequester | Decision Period=5 |
| RayPerceptionSensorComponent3D | 1개만 (중복 제거됨) |
| DeerAgent / TigerAgent (Script) | — |
| Animator | (시각용, 학습 영향 없음) |

### RayPerceptionSensor 설정 차이
| 항목 | Deer | Tiger |
|---|---|---|
| Detectable Tags | Predator, Wall, Food, Bush | Prey, Wall |
| Rays Per Direction | 5 | 5 |
| Max Ray Degrees | 60° | 60° |
| Ray Length | 6 | 6 |
| Vertical Offset | 0.7 | 0.5 |

### 스크립트 위치
- `Assets/Scripts/EcosystemManager.cs` — 스폰, 리셋, Phase 토글
- `Assets/Scripts/DeerAgent.cs` — 사슴 행동 로직
- `Assets/Scripts/TigerAgent.cs` — 호랑이 행동 로직

---

## 3. 보상 설계 (최종 조정 후)

### 사슴 (Deer)
| 사건 | 보상 |
|---|---|
| 매 step 생존 | `+0.001` |
| 호랑이에게 잡힘 | `-1.0` |

### 호랑이 (Tiger)
| 사건 | 보상 |
|---|---|
| 매 step 시간 페널티 | `-0.0005` ← 옵션 C 조정 (원래 -0.001) |
| 사슴 사냥 성공 | `+1.5` ← 옵션 C 조정 (원래 +1.0) |

### 30초 에피소드 기준 누적 보상 시뮬레이션
| 상황 | Deer 누적 | Tiger 누적 |
|---|---|---|
| 사슴 30초 생존 | +1.5 | (시간 페널티만) -0.75 |
| 사슴 잡힘 (15초 시점) | -1.0 + 0.015 ≈ -0.99 | +1.5 - 0.0075×15×50 ≈ +0.94 |
| 호랑이 0마리 사냥 | — | -0.75 |
| 호랑이 1마리 사냥 | — | +0.75 |
| 호랑이 5마리 다 잡음 | — | +6.75 |

→ 호랑이는 1마리만 잡아도 흑자, 사슴은 30초 도망에 성공해야 +1.5 확보. 양쪽 모두 능동 행동이 이득인 균형.

### Episode 종료 조건 (둘 중 먼저)
1. 모든 사슴 사망 (`aliveDeerCount == 0`) → `EcosystemManager.OnDeerCaught` → `ResetEpisode`
2. **30초 경과** (`maxEpisodeSeconds = 30f`) → `EcosystemManager.Update`의 시간 체크 → `ResetEpisode`

### Episode 동기화 (전체 에이전트 일괄 종료)
`ResetEpisode`에서:
- 모든 사슴: `SetActive(true)` + `RespawnAt(GetSpacedPosition, RandomRotation)` + `EndEpisode()`
- 모든 호랑이: `RespawnAt(...)` + `EndEpisode()`

→ 사슴/호랑이 episode가 같은 시점에 정산되어 학습 신호가 대칭적이다.

---

## 4. 1차 학습 — 디버깅 여정

### 시작 상태의 문제점

외부 에셋(ithappy Animals_FREE)의 프리팹을 학습용으로 그대로 활용하면서 다음 비정상 상태가 잠재해 있었다.

#### 문제 1: abstract `Unity.MLAgents.Agent` 컴포넌트 중복 부착
- 메인 GameObject에 `DeerAgent` (또는 `TigerAgent`) 외에 ML-Agents 패키지의 abstract `Agent` 베이스 클래스 자체가 별도 컴포넌트로 부착돼 있었음
- GUID: `88b6042bc9a5d4aa58d931eae49442e5` (ML-Agents 패키지 `Runtime/Agent.cs`)
- 추정 원인: 옛 ML-Agents 버전에서 abstract가 아니던 시절의 잔재
- 결과: Academy가 매 FixedUpdate마다 `ForcedFullReset()` 무한 루프 → `OnEpisodeBegin`만 반복되고 `CollectObservations` / `OnActionReceived`에 절대 도달하지 못함 → 에이전트가 안 움직임

#### 문제 2: `RayPerceptionSensorComponent3D` 중복
- Prefab에 1개 부착된 상태에서, Scene PrefabInstance의 `m_AddedComponents`에 또 1개 부착돼 있었음
- 두 sensor 모두 동일한 `m_SensorName: RayPerceptionSensor`
- 결과: "Sensor names must be unique" 경고 + 관측값 차원 의도와 다름

#### 문제 3: 초기에 잘못 받은 가설 — `CharacterController` / `CreatureMover`
- 외부 소스에서 "외부 에셋의 CharacterController/CreatureMover를 제거해야 한다"는 가설을 받았으나
- 실제 Grep 검증 결과 두 컴포넌트는 **이미 프리팹에 없었음**
- 진짜 원인은 위 문제 1, 2였다는 점을 직접 디버깅으로 발견

#### 문제 4: Tiger episode가 영원히 종료되지 않음
- 원래 코드: 사슴 5마리가 전부 잡혀야만 `ResetEpisode` 호출 → 호랑이 `EndEpisode`
- 사슴이 회피를 조금만 학습하면 5마리 다 잡기 어려움
- BehaviorParameters의 `MaxStep: 0` (무한) → 자동 종료도 없음
- 결과: TensorBoard에 `No episode was completed since last summary` 경고, Tiger 학습 신호 부재

#### 문제 5: 보상 균형 불일치
- 원래 보상 (시간 페널티 -0.001/step) 30초 누적 시 -1.5
- 사냥 보상 +1.0/마리보다 시간 페널티가 큼
- 호랑이는 "절대 이득 불가" 신호를 받아 학습 좌절 (Std=0.002로 모든 episode가 -1.5에 수렴)

#### 문제 6: Unity Editor 학습 timeout
- Editor에서 mlagents-learn 실행 시 약 20,000~40,000 step에서 `UnityTimeOutException` 발생
- 원인: Editor의 렌더링/Inspector 오버헤드로 step 응답이 60초 초과
- 결과: Python worker 재시작 실패 → mlagents-learn 종료

### 적용한 해결책

| 문제 | 해결 |
|---|---|
| 문제 1 (abstract Agent) | Deer/Tiger 프리팹 + SampleScene 양쪽에서 abstract Agent 컴포넌트 정의 + GameObject m_Component 리스트 엔트리 + PrefabInstance addedObject 참조 모두 제거 (총 4곳) |
| 문제 2 (sensor 중복) | SampleScene의 중복 RayPerceptionSensor(fileID 1182600756, 1684124400) 정의 + addedObject 제거 |
| 문제 4 (Tiger episode) | `EcosystemManager`에 `maxEpisodeSeconds=30f` 필드 + `Update()` 시간 체크 강제 리셋 추가 |
| 문제 4 보완 (episode 비대칭) | `ResetEpisode`에서 사슴도 `EndEpisode()` 호출 + DeerAgent/TigerAgent의 `OnEpisodeBegin`에서 `Respawn()` 제거 (위치는 매니저 RespawnAt 담당) + DeerAgent.GetCaught의 EndEpisode 제거 |
| 문제 5 (보상 균형) | TigerAgent: 시간 페널티 `-0.001 → -0.0005`, 사냥 보상 `+1.0 → +1.5` |
| 문제 6 (timeout) | Editor 학습 포기, Unity Build 생성 후 `mlagents-learn --env=...exe --no-graphics` 사용 |

---

## 5. 1차 학습 결과

### 학습 명령 (최종 성공)
```cmd
mlagents-learn ecosystem_config.yaml ^
  --env=C:\dev\Unity\Predator-Prey\Build\Predator-Prey.exe ^
  --no-graphics --force
```
(`--run-id` 누락으로 기본 폴더 `ppo`에 저장됨)

### 결과 위치
`C:\dev\mlgents_project\results\ppo\`

### 학습량
| Brain | 최종 step |
|---|---|
| Tiger | **4,249,150 step** |
| Deer | **3,000,005 step** |

(max_steps 3M 설정. Tiger가 더 많은 건 episode 종료 시점 차이로 정상.)

### 최종 모델
- `results/ppo/Tiger.onnx`
- `results/ppo/Deer.onnx`

### 보존된 체크포인트
- `keep_checkpoints: 5` 설정이라 후반 5개만 남음
- `Deer/Deer-2699986.onnx`, `Deer-2799982.onnx`, ..., `Deer-3000005.onnx`
- `Tiger/Tiger-3899978.onnx`, ..., `Tiger-4249150.onnx`

### ecosystem_config.yaml 변경 사항 (다음 학습 대비)
- `keep_checkpoints: 5 → 30` (Deer/Tiger 모두)
- `checkpoint_interval: 100000` (유지)
- → 다음 학습에서 100k step마다 체크포인트 30개 보존 → 발표 영상용 단계별 비교 가능

---

## 6. 다음 단계 — 옵션 B (PyTorch 직접 구현)

### 6.1 결정 사항
- **신경망 구조 + 학습 알고리즘을 100% 본인 직접 구현** (딥러닝 개론 수업 요구사항)
- 단, **PPO 알고리즘 본체는 시간에 따라 외부 구현(CleanRL 등) 참조 가능** (향후 결정)
- Unity 환경(이미 만든 것)은 그대로 활용

### 6.2 아키텍처

```
┌─────────────────────────────────────┐
│ Unity Build (이미 만들어둔 환경)        │
│  - EcosystemManager, DeerAgent,     │
│    TigerAgent (Unity C#)            │
│  - BehaviorParameters: Default      │
│  - 학습 안 함, 환경 역할만             │
└──────────────┬──────────────────────┘
               │ gRPC (mlagents-envs)
               │
┌──────────────▼──────────────────────┐
│ Python (100% 직접 구현)              │
│  - networks.py                      │
│  - ppo.py                           │
│  - buffer.py                        │
│  - train.py                         │
└─────────────────────────────────────┘
```

### 6.3 ML-Agents 사용 범위 명확화
| 모듈 | 사용 여부 |
|---|---|
| `mlagents` (PPO trainer, mlagents-learn) | **❌ 안 씀** |
| `mlagents_envs` (Unity 통신) | ✅ 사용 (환경 인터페이스만) |

### 6.4 Python 파일 구조 (예정)
```
C:\dev\mlgents_project\
├── ecosystem_config.yaml      ← ML-Agents 비교군 학습용 (보존)
├── PROJECT_PLAN.md            ← 이 문서
├── results\                   ← ML-Agents 학습 결과 보존
└── my_drl\                    ← ★ 본인 직접 구현 영역 (앞으로 추가)
    ├── verify_env.py          ← 환경 연결 검증 (가장 먼저)
    ├── networks.py            ← MLP, CNN 정책/가치망 (★ 핵심)
    ├── ppo.py                 ← PPO 손실 계산
    ├── buffer.py              ← 경험 버퍼 (rollout 저장)
    ├── train.py               ← 메인 학습 루프
    ├── utils.py               ← 로깅, 시각화
    └── analyze\               ← 학습 후 분석 코드
        ├── plot_curves.py     ← matplotlib 학습 곡선
        ├── visualize_weights.py ← 가중치 시각화
        └── grad_cam.py        ← CNN attention 시각화
```

### 6.5 핵심 직접 구현 컴포넌트 (수업 어필 포인트)

#### `networks.py` (MLP 정책망 예시)
```python
class MLPPolicy(nn.Module):
    def __init__(self, obs_dim, action_dim, hidden=256, dropout=0.0):
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Linear(obs_dim, hidden), nn.ReLU(),
            nn.Dropout(dropout),                  # ← 실험 3
            nn.Linear(hidden, hidden), nn.ReLU(),
        )
        self.mean_head = nn.Linear(hidden, action_dim)
        self.log_std = nn.Parameter(torch.zeros(action_dim))
    ...
```

→ "Dropout 비율 0%, 20%, 40% 비교" 가 한 줄 파라미터 변경으로 가능.

#### `networks.py` (CNN 정책망)
```python
class CNNPolicy(nn.Module):
    def __init__(self, action_dim):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(3, 32, 8, stride=4), nn.ReLU(),
            nn.Conv2d(32, 64, 4, stride=2), nn.ReLU(),
            nn.Conv2d(64, 64, 3, stride=1), nn.ReLU(),
            nn.Flatten(),
        )
        ...
```

→ 실험 1 (CNN vs MLP)의 CNN 측 네트워크.

---

## 7. 실험 계획

### 실험 1: CNN vs MLP
- **MLP**: 현재 RayPerceptionSensor 기반 벡터 관측 + MLPPolicy
- **CNN**: Camera Sensor 추가 (84×84 이미지) + CNNPolicy
- **변수 통제**: 입력 방식 외 모든 하이퍼파라미터 동일
- **측정 지표**:
  - 평균 episode reward (Mean Reward)
  - 평균 episode 길이 (생존 시간)
  - 학습 수렴 속도 (10만 step당 reward 증가율)
- **제약**: CNN 학습은 무거우니 max_steps를 500k~1M로 축소

### 실험 2: Mode Collapse 유도 (학술적 차별화)
- 호랑이의 Learning Rate를 의도적으로 높임 (`3e-4 → 1e-2`)
- 또는 호랑이만 큰 네트워크 (비대칭)
- **객관적 측정 지표** (기획서 보완):
  - 행동 entropy 추적 (낮으면 단조) — `Policy/Entropy` TensorBoard
  - 사슴 trajectory 분산 (이동 경로 다양성)
  - 사슴 평균 생존 시간 / Tiger 평균 사냥 횟수 비율
- **이론적 연결**: GAN의 Mode Collapse(Goodfellow et al., 2014)와 구조적 유사성

### 실험 3: Regularization 적용
- Dropout 비율 0%, 20%, 40% 비교 (networks.py 인자 변경)
- BatchNorm 적용/미적용 비교
- **일반화 측정**: 학습 후 약간 다른 환경(부쉬 위치 변경 등)에서 테스트
- 다중 시드 (3~5개)로 통계 검증 (t-test)

---

## 8. 발표 영상 계획

### 워크플로우 (확정)
1. `ecosystem_config.yaml`의 `keep_checkpoints: 30` 으로 재학습
2. Unity Recorder 패키지 설치 (`com.unity.recorder`)
3. 체크포인트 .onnx를 Assets/Models로 복사
4. 단계별로 BehaviorParameters의 Model 슬롯에 끼우고 Recorder로 녹화

### 권장 단계별 비교 (체크포인트 비교 영상)
| 단계 | Deer .onnx | Tiger .onnx | 영상 라벨 |
|---|---|---|---|
| 학습 초기 | Deer-100000 | Tiger-100000 | "10만 step (어리바리)" |
| 초중기 | Deer-500000 | Tiger-500000 | "50만 step (어설픈 추격)" |
| 중후기 | Deer-1500000 | Tiger-1500000 | "150만 step (회피 패턴 형성)" |
| 학습 완료 | Deer-3000000 | Tiger-3000000 | "300만 step (영리한 사냥/회피)" |

### 권장 카메라 설정
- 1920×1080 Full HD
- Game View `Maximize On Play` 체크
- Main Camera: Position `(0, 30, -25)`, Rotation `(45, 0, 0)` — 위에서 비스듬히

### 부가 영상 (실험 1 발표용)
- "호랑이의 1인칭 시점" 카메라 추가 (호랑이 자식 GameObject로)
- CNN 학습 후 Grad-CAM 시각화 영상

---

## 9. 시간 일정 (4주차 마감 기준)

| 작업 | 예상 시간 | 우선순위 |
|---|---|---|
| **즉시** |  |  |
| 본 문서 작성 | 완료 | — |
| Phase 1 재학습 (체크포인트 30개) | 1시간 | 🔴 |
| Unity Recorder로 체크포인트 비교 영상 녹화 | 2~3시간 | 🔴 |
| TensorBoard 그래프 스크린샷 정리 | 1시간 | 🔴 |
| **이번 주** |  |  |
| `verify_env.py` (mlagents-envs 환경 연결 검증) | 4시간 | 🔴 |
| `networks.py` (MLPPolicy, ValueNet) | 2시간 | 🔴 |
| `buffer.py`, `train.py` 골격 작성 | 1일 | 🔴 |
| **다음 주 (3주차)** |  |  |
| A2C → PPO 학습 루프 완성 | 1~2일 | 🔴 |
| 학습 검증 (보상 곡선 ↑ 확인) | 1일 | 🔴 |
| ML-Agents 결과와 학습 곡선 비교 | 4시간 | 🟡 |
| **3주차 후반** |  |  |
| 실험 2 (Mode Collapse, LR 조작) | 1~2일 | 🔴 |
| 실험 3 (Dropout 적용) | 1일 | 🔴 |
| **4주차** |  |  |
| 실험 1 (CNN 정책망 추가 + Camera Sensor) | 1~2일 | 🟡 |
| 다중 시드 학습 + t-test 분석 | 1~2일 | 🟡 |
| 분석 코드 (가중치 시각화, Grad-CAM) | 1~2일 | 🟡 |
| 발표 슬라이드 + 최종 영상 편집 | 2일 | 🔴 |

🔴 필수, 🟡 차별화 (시간 되면)

### 위험 시 cut 우선순위
시간 부족 시 다음 순서로 제거:
1. 분석 코드 일부 (Grad-CAM 등) — TensorBoard 기본 그래프로 대체
2. 다중 시드 (5→3개) — 통계 신뢰도 약화 수용
3. 실험 1 (CNN) — 학습 무거우니 제거 → 실험 2, 3에 집중
4. Phase 2, 3 (부쉬, 먹이) — Phase 1만으로 발표

---

## 10. 위험 요소와 대응

| 위험 | 대응 |
|---|---|
| PPO 직접 구현이 학습 안 됨 | 처음엔 A2C로 시작 → 검증 후 PPO 확장. 또는 CleanRL 단일 파일 참조 후 본인 코드로 수정 |
| Unity ↔ Python 통신 오류 | mlagents-envs는 안정적. Build 옵션 (`no_graphics`) 정확히 매칭 |
| 다중 에이전트 처리 복잡 | Deer/Tiger 별 brain 분리 (이미 그렇게 구성됨). 각 brain 별도 정책망 학습 |
| 학습 시간 부담 | Build + no-graphics 활용. ML-Agents와 동등한 속도 |
| Phase 2 부쉬 시각 차단 동작 안 함 | Phase 2 진입 전 부쉬 Collider가 RayPerceptionSensor를 차단하는지 별도 테스트 |
| 4주 마감 부담 | 위 cut 우선순위대로 단계적 축소 |

---

## 11. 발표 어필 구조 (수업 채점 관점)

### "역할 분담"을 명확히 한 발표 구조

```
[1] 환경 설계 (Unity C#) — 100% 직접 구현
    - EcosystemManager, DeerAgent, TigerAgent
    - 보상 함수 + 균형 검증 (옵션 C 조정 과정)
    - Episode 동기화 메커니즘
    - 외부 에셋 통합 시 발견한 시스템 이슈 해결
      (abstract Agent 컴포넌트, sensor 중복, episode 무한 지속)

[2] 강화학습 알고리즘 (Python PyTorch) — 직접 또는 참조
    - PPO Loss (clip, value, entropy)
    - GAE advantage 계산
    - 경험 버퍼, 학습 루프
    - (PPO 본체 외부 참조 시 명확히 명시)

[3] 신경망 아키텍처 (Python PyTorch) — 100% 직접 설계
    - MLPPolicy, ValueNet
    - CNNPolicy
    - Dropout 적용 모델

[4] 검증
    - 직접 구현 학습 곡선 vs ML-Agents 표준 학습 곡선

[5] 핵심 실험
    - 실험 1: MLP vs CNN
    - 실험 2: LR 조작 Mode Collapse (GAN 연결)
    - 실험 3: Dropout 비율별 일반화

[6] 분석
    - 학습 곡선 (Cumulative Reward, Episode Length, Policy Entropy)
    - 가중치 시각화 (MLP first layer)
    - Grad-CAM (CNN attention) — 실험 1 후
    - 다중 시드 t-test
```

### 차별화 포인트
1. **환경 디버깅 여정** — abstract Agent 컴포넌트 발견 → ForcedFullReset 무한 루프 분석 → 해결 과정. 보고서의 "방법론" 또는 "한계 극복" 절에 1~2페이지 분량으로 가치 있음
2. **보상 균형 분석** — 시간 페널티 vs 사냥 보상의 정량 분석 (RL 보상 설계 직관)
3. **GAN Mode Collapse와 다중 에이전트 RL 연결** — 학술적 깊이
4. **직접 구현 vs 표준 구현 비교** — 본인 구현 검증

---

## 12. 즉시 할 일 (이 문서 작성 후)

1. **Phase 1 재학습 시작** (백그라운드)
   ```cmd
   mlagents-learn ecosystem_config.yaml ^
     --env=C:\dev\Unity\Predator-Prey\Build\Predator-Prey.exe ^
     --run-id=phase1_final --no-graphics --force
   ```

2. **재학습 진행 중 병행:**
   - `my_drl/` 폴더 생성
   - `verify_env.py` 작성 (mlagents-envs로 환경 연결 검증)

3. **재학습 끝나면:**
   - Unity Recorder 설치
   - 체크포인트 단계별 비교 영상 녹화

4. **이후:**
   - `networks.py` 작성 시작
   - PPO/A2C 알고리즘 결정 (직접 구현 vs CleanRL 참조)

---

## 13. 참고 자료

### 외부 PPO 구현 (시간 부족 시 참조용)
- **CleanRL**: https://github.com/vwxyzjn/cleanrl
  - `ppo_continuous_action.py` 단일 파일 (400줄, 주석 충실)
- **minimalRL**: https://github.com/seungeunrho/minimalRL
  - `ppo.py` 100줄 (한국어 주석)

### 학술 레퍼런스 (발표 인용용)
- Goodfellow et al. (2014) - GAN 원조 논문 (Mode Collapse 개념)
- Bansal et al. (2017) - Emergent Complexity via Multi-Agent Competition
- Schulman et al. (2017) - PPO 원조 논문

### Unity ML-Agents 공식
- Python API: https://github.com/Unity-Technologies/ml-agents/blob/main/docs/Python-LLAPI.md
- mlagents-envs `UnityEnvironment` 사용법 참조

---

## 14. 변경 이력

| 날짜 | 변경 |
|---|---|
| 2026-05-29 | 1차 학습 디버깅 시작, abstract Agent 컴포넌트 발견 및 제거 |
| 2026-05-29 | sensor 중복 제거, episode 동기화 매니저 추가 |
| 2026-05-29 | 보상 균형 옵션 C 적용 (시간 페널티 0.5배, 사냥 보상 1.5배) |
| 2026-05-29 | Build 학습으로 3M step 정상 완료 (`results/ppo/`) |
| 2026-05-30 | `keep_checkpoints: 30` 수정, 발표 영상 워크플로우 결정 |
| 2026-05-30 | 옵션 B (PyTorch 직접 구현) 진입 결정. 본 문서 작성 |
| 2026-05-30 | Inference 검증 세션: prefab 참조 NULL → 재연결, Heuristic Input API 충돌 → 비활성화. **inference 모드 정상 작동 확인** (Episode #1~3 정상 진행, 호랑이 학습된 정책으로 사슴 추적 성공) |
| 2026-06-05 | **학습 시각화 Phase 1 (HUD 텍스트) + Phase 2 (라인 차트) 구현 완료.** HudDisplay.cs(통계 텍스트), ChartDisplay.cs(Texture2D 라인 차트) 추가. EcosystemManager에 통계 트래킹 + 차트 히스토리 누적. Canvas 설정 트러블슈팅(World Space→Overlay, 중복 Canvas 정리) |
| 2026-06-05 | **옵션 B(PyTorch 직접 구현) 전체 5개 파일 완성 + 실제 학습 작동 확인.** verify_env.py(환경 연결), networks.py(Actor/Critic), buffer.py(GAE), ppo.py(PPO clip), train.py(Unity 연결 학습 루프). GPU(CUDA) 학습. 스모크 테스트 2 iter 정상. 강화학습 기초부터 사용자 학습 병행 |

---

## 15. 다음 세션 시작 지점 (2026-06-05 옵션 B 완성 후 갱신)

### ★ 가장 최근 세션(2026-06-05 후반) — 옵션 B 전체 완성, 학습 작동

**목표 달성**: PyTorch로 신경망+학습 알고리즘을 직접 구현해 Unity 환경에서 실제 학습이 돌아가는 것까지 완성. 사용자가 강화학습이 처음이라 기초부터 설명하며 진행.

**완성한 5개 파일** (`C:\dev\mlgents_project\my_drl\`):
| 파일 | 역할 | 검증 |
|---|---|---|
| `verify_env.py` | mlagents_envs로 Unity Build 연결, obs/action 구조 확인 | ✅ 실행 성공 |
| `networks.py` | MLPActor(가우시안 정책)+MLPCritic, 직교초기화, Dropout 인자(실험3용) | ✅ self-test |
| `buffer.py` | RolloutBuffer, GAE advantage 계산 | ✅ self-test |
| `ppo.py` | PPOAgent, PPO clip 손실(policy+value+entropy), flat batch update | ✅ self-test |
| `train.py` | Unity 연결 전체 학습 루프, 두 brain 동시, 보상 타이밍/동적 agent 처리 | ✅ 스모크 2 iter |

**확정된 환경 구조** (verify_env.py로 확인):
- Deer: obs_dim=72 (RayPerception 66 + VectorSensor 6), action continuous 2
- Tiger: obs_dim=50 (RayPerception 44 + VectorSensor 6), action continuous 2
- ⚠️ action_spec에 의도치 않은 discrete_branches=(1,) → train.py에서 0 더미로 처리. Unity에서 추후 제거 권장
- ⚠️ agent 각 6마리 (Build 5/29 시점, Scene 원본 1쌍 포함). 재빌드 시 5마리로 정리

**핵심 구현 결정**:
- Actor/Critic 분리형 (공유백본 아님) — 명확성/디버깅 우선
- 가우시안 정책: mean은 신경망, log_std는 학습 파라미터
- multi-agent + ML-Agents 동적 처리: agent_id별 pending dict로 보상 타이밍 해결(보상이 다음 step에 옴), per-agent trajectory로 GAE 계산 후 flat하게 합쳐 PPO update
- buffer.py의 RolloutBuffer는 단일/고정 환경용 깔끔 버전(개념·self-test), 실제 train.py는 동적 agent 때문에 자체 compute_gae 함수 사용(공식 동일)
- GPU(CUDA) 사용, torch 2.2.2+cu121

**실행 방법**:
```
conda activate mlagents   (또는 C:\Users\doky0\anaconda3\envs\mlagents\python.exe)
cd C:\dev\mlgents_project\my_drl
python train.py
# 스모크: $env:ITERS='2'; $env:ROLLOUT='400'; python train.py
# 인코딩 깨지면: $env:PYTHONIOENCODING='utf-8'; chcp 65001
```

### 다음 세션 첫 작업 (옵션 B 실용화)
지금은 "학습이 돈다"까지. 실용화에 필요한 순서:
1. **모델 저장/로드** — train.py에 `torch.save(actor/critic state_dict)` 추가 (학습 결과 보존 필수)
2. **로깅** — TensorBoard(`torch.utils.tensorboard`) 또는 csv로 iter별 ret/entropy/loss 기록 → 학습 곡선 그래프 (보고서용)
3. **본격 학습** — 200 iter 돌려 사슴 ret↑/호랑이 ret↑ 추세 확인 (수렴까지 시간 소요, GPU라 빠름)
4. **Phase 3 시각화** — SideChannel로 train.py가 reward/entropy를 Unity로 전송 → 오늘 만든 HUD/ChartDisplay가 실시간 학습곡선 표시 (원래 사용자 요구의 최종 그림)
5. 환경 정리 — discrete branch 제거, agent 5마리 재빌드

### 그 다음 실험 (계획서 7절)
- 실험2 (Mode Collapse): 호랑이 lr 높이거나 비대칭 네트워크 → entropy 추적
- 실험3 (Dropout): networks.py의 dropout 인자 0/0.2/0.4 비교 (이미 인자 넣어둠)
- 실험1 (CNN): Camera Sensor 추가 + CNNPolicy (무거우니 마지막)

### 가장 최근 세션(2026-06-05 전반)에서 한 일 — 학습 시각화
**목표**: Unity 화면에서 학습 진행 상황(사냥/생존 통계, 추세 그래프)을 실시간으로 보기

**Phase 1 — HUD 텍스트 패널 (완료)**
- `Assets/Scripts/HudDisplay.cs` 신규: 0.1초마다 TextMeshPro 갱신
- 표시 내용: Episode #, 경과시간/30s, 남은 사슴, 이번 episode 사냥수, 최근 N(20) episode 평균 사냥수·평균 생존시간·zero-catch율·full-clear율
- 사냥 효율 따라 색상 코딩(녹색<30%<노랑<60%<빨강)
- `EcosystemManager.cs` 수정: private 통계 필드 public 노출(`aliveDeerCount`, `episodeStartTime`, `episodeCount`, `currentEpisodeCatches`), rolling Queue 통계, 헬퍼 메서드 5개(`AvgSurvival`, `AvgCatches`, `ZeroCatchRate`, `FullClearRate`, `RecentEpisodeCount`)

**Phase 2 — 라인 차트 (완료)**
- `Assets/Scripts/ChartDisplay.cs` 신규: Texture2D 기반 자작 라인 차트(외부 패키지 의존성 0, Bresenham 직선)
- 빨강 = 평균 사냥 효율(0~5), 파랑 = 평균 생존시간(0~30s), episode마다 갱신
- `EcosystemManager.cs`에 `catchAvgHistory`, `survivalAvgHistory` List + ResetEpisode에서 rolling 평균 누적(maxHistory=150)
- XCharts 패키지는 버전별 API 차이 컴파일 에러 위험으로 배제, 자작 선택

**Unity Editor 설치 (사용자가 수동으로 함)**
- Canvas(Screen Space - Overlay) + HudText(TextMeshProUGUI, 좌상단) + ChartImage(RawImage, 우상단)
- 트러블슈팅 기록: ① Canvas를 World Space로 잘못 설정 → 텍스트가 카메라 따라 움직임 → Overlay로 수정 ② 중복 Canvas 2개 → 빈 것 정리 ③ Screen Space-Camera 시도 시 Render Camera 미지정으로 Game뷰 안 보임 → Overlay 복귀 권장
- 카메라 앵글: `GameObject > Align With View`(Ctrl+Shift+F)로 Scene 시점을 Main Camera에 복사하는 법 안내

**⚠️ 핵심 한계**: 현재 inference 모드(정책 고정)라 차트 선이 평평함(추세 없음). 진짜 학습 곡선은 **학습이 돌아가야** 나옴 → 옵션 B에서 PyTorch가 SideChannel로 reward 전송 시(Phase 3) 차트가 살아남. 지금 차트는 "그릇", 학습이 내용을 채움.

### Inference 검증 세션(2026-05-30)에서 확인된 것
- ✅ Unity Build 환경에서 학습된 `.onnx` 모델 inference 정상 작동
- ✅ Episode 사이클 정상 (30초 timeout reset, 모든 에이전트 동기 재배치)
- ✅ 호랑이가 학습된 정책으로 사슴 추적·포획 (평균 1.33마리/episode)
- ✅ 사슴이 회피 행동 일부 학습 (5마리 다 안 잡힘)

### 이번 세션에서 추가로 해결한 이슈
1. **Scene 원본 객체 삭제 → prefab 참조 NULL**: EcosystemManager Inspector에 Scene 인스턴스가 끌어다 놓여 있었음. Project의 `.prefab` 파일로 재연결 필요했음. → 해결: `Deer_001.prefab`, `Tiger_001.prefab`을 직접 드래그
2. **Input System 충돌 (InvalidOperationException 폭주)**: DeerAgent/TigerAgent의 `Heuristic()`에서 옛 `Input.GetAxis()` 호출 — Player Settings의 Active Input Handling이 새 Input System Package로 설정돼 있어서 충돌. → 해결: Heuristic 메서드를 `a[0]=0, a[1]=0` 반환으로 변경. 학습된 모델 또는 mlagents-learn 연결 시에는 어차피 Heuristic 호출 안 되므로 무해.
3. **현재 검증 로그 결과**:
   - Episode #1: 17.4s/24.2s에 사슴 2마리 잡힘, 30s timeout
   - Episode #2: 8.9s에 사슴 1마리 잡힘, 30s timeout
   - Episode #3: 23.3s에 사슴 1마리 잡힘, 30s timeout

### 다음 세션 시작 시 첫 번째 결정
세 가지 선택지 중 우선순위 정하기:

**A. 발표 영상 녹화 (가장 우선)**
- Unity Recorder 패키지 설치 (`Window > Package Manager > Unity Registry > Recorder`)
- 현재 `results/ppo/`는 `keep_checkpoints: 5`로 학습됐기 때문에 후반 5개만 있음 (Deer-2699986 ~ Deer-3000005)
- 진짜 단계별 비교 원하면 `phase1_final` run-id로 재학습 필요 (`keep_checkpoints: 30` 적용된 config 사용)
- 또는 현재 가진 5개 후반 ckpt로 "후반 수렴 단계 비교" 영상만 만드는 것도 옵션

**B. 추가 학습 (선택)**
```cmd
mlagents-learn ecosystem_config.yaml ^
  --env=C:\dev\Unity\Predator-Prey\Build\Predator-Prey.exe ^
  --run-id=phase1_final --no-graphics
```
- 처음부터 새로 학습 (이전 `ppo` 결과 보존)
- `keep_checkpoints: 30`이 이미 적용됐으므로 단계별 체크포인트 30개 확보됨
- 약 1시간 소요 (3M step)

**C. 옵션 B 진입 (PyTorch 직접 구현)**
- `C:\dev\mlgents_project\my_drl\` 폴더 생성
- `verify_env.py` 작성으로 mlagents-envs 연결 검증부터 시작
- 그 다음 `networks.py` (MLPPolicy, ValueNet)
- 4주차 마감 고려하면 가능하면 빨리 시작하는 것이 안전

### 다음 세션 시작 시 권장 순서 (2026-06-05 갱신)
시각화 그릇(HUD+차트)은 다 만들어졌고, 이제 **그 안을 채울 학습**이 필요. 따라서:
1. **C (옵션 B) 진입을 메인으로** — `my_drl/verify_env.py`부터. 시각화를 의미있게 만들려면 학습이 돌아야 하고, 4주차 마감상 가장 급함
2. C의 학습 루프가 돌기 시작하면 **Phase 3 (SideChannel)** 추가 — PyTorch가 reward/entropy를 Unity로 보내 HUD·차트에 실시간 표시. 이때 ChartDisplay가 진짜 학습 곡선으로 살아남
3. A(영상)·B(재학습)는 발표 직전으로 미뤄도 됨 (이미 `results/ppo/`에 학습된 모델 있음)

→ 즉 다음 세션 첫 작업: **`C:\dev\mlgents_project\my_drl\` 폴더 생성 + `verify_env.py` 작성** (mlagents-envs로 Build 연결, observation/action shape 출력 확인)

### 다음 세션 시작 시 확인할 환경 상태
- ✅ Unity 프로젝트: `c:\dev\Unity\Predator-Prey\` (정상)
- ✅ Unity Build: `c:\dev\Unity\Predator-Prey\Build\Predator-Prey.exe` (정상)
  - ⚠️ 단, HUD/ChartDisplay 추가 후 **Build를 다시 안 했을 수 있음**. 옵션 B는 Build로 학습하므로, 시각화까지 Build에 반영하려면 재빌드 필요 (학습 자체엔 시각화 불필요하니 급하진 않음)
- ✅ ML-Agents 학습 결과: `c:\dev\mlgents_project\results\ppo\` (Tiger.onnx, Deer.onnx)
- ✅ ecosystem_config.yaml: `keep_checkpoints: 30` 적용됨
- ✅ 시각화 스크립트: `Assets/Scripts/HudDisplay.cs`, `Assets/Scripts/ChartDisplay.cs` (신규), `EcosystemManager.cs`(통계+히스토리 추가됨)
- ⚠️ Unity Scene `SampleScene.unity`:
  - EcosystemManager: Deer/Tiger Prefab 정상 연결, Bush/Food = None(Phase 1)
  - Canvas(Overlay) + HudText(좌상단) + ChartImage(우상단) 배치됨
  - ⚠️ **저장(Ctrl+S) 여부 확인** — 세션 중 일부 변경이 미저장일 수 있음
- ⚠️ Deer_001.prefab / Tiger_001.prefab BehaviorParameters Model 슬롯: inference 동작했으므로 .onnx 끼워져 있음. (옵션 B에서 직접 학습 시엔 Behavior Type을 Default로 두고 Python이 제어)
- ⚠️ Unity Player Settings:
  - Active Input Handling: Input System Package (그대로 둠)
  - Heuristic 메서드는 빈 액션 반환하도록 수정됨 (DeerAgent.cs, TigerAgent.cs)

### 시각화 후속 작업 (나중에, 옵션 B 학습 붙은 뒤)
- **Phase 3 (SideChannel)**: PyTorch `train.py`에서 `FloatPropertiesChannel` 또는 `EnvironmentParameters`로 `tiger_reward_mean`, `deer_reward_mean`, `policy_entropy`, `total_step` 전송 → Unity HudDisplay/ChartDisplay가 받아서 표시. 이게 붙어야 "학습이 점점 되는 과정"이 그래프로 보임 (원래 사용자 요구의 핵심)
- **Phase 4 (영상 어필)**: 사슴 TrailRenderer(이동 경로 잔상), 잡힌 위치 빨간 마커, 호랑이 1인칭 카메라 — 발표 영상 직전에
- 차트 다듬기: 축 레이블, 범례 텍스트("🔴 사냥효율 🔵 생존시간"), 더 큰 텍스처 등은 여유 시

---

## 16. 세션 로그 (2026-06-06 ~ 06-08) — 옵션 B 실용화·재학습·발표덱·첫 실험

### 16.1 옵션 B 코드 완성 (`my_drl/`)
- `networks.py` (MLPActor 가우시안정책 + MLPCritic, 분리형, **dropout 완전 제거 = 순수 표준 PPO**, act_deterministic 추가)
- `buffer.py` (GAE), `ppo.py` (PPO clip + save/load + act_eval + **weight_decay 인자**), `train.py` (학습루프)
- `play.py` (체크포인트 → Unity 창 재생, 영상촬영용. --tag/--steps/--speed/--width/--height, graceful 종료)
- `plot.py` (train_log.csv → reward.png/overview.png, Malgun Gothic, --smooth)
- `compare.py` (여러 run 곡선 overlay 비교 — 실험용)
- train.py 기능: 모델저장/스냅샷(SAVE_EVERY), CSV로깅, resume(연속 iter번호), 시간측정, **RUN(실험분리 runs/<RUN>/)·WD(L2)** 환경변수, StatsSideChannel 등록(경고 제거)

### 16.2 환경 재빌드 이력
- **v1(옛)**: 사슴/호랑이 6마리. 300 iter 학습 → 사슴 우세 + iter~200 호랑이 돌파(군비경쟁 진동) 확인
- **v2 재빌드**: **5마리씩**, 호랑이 시야 버프(FOV 60→70°, range 6→10), 후진 금지([0,1]). 2000 iter → **버프에도 사슴 압도(속도6.5>6.0이 결정적)**. 단 호랑이가 벽에 끼면 못 빠져나옴
- **v3 재빌드**: 후진 약간 허용(move clamp [−0.3, 1], 벽탈출용). **1000→2000 iter(resume)** → **진짜 군비경쟁**(여러 교차, iter~1450 호랑이 최대돌파 후 사슴 반격, 끝 균형). 발표용 최고 곡선
- ⚠️ **재빌드 함정(필수 확인)**: 에이전트 BehaviorParameters의 **Behavior Type = Default**(0). InferenceOnly(2)면 빌드가 옛 onnx로 혼자 돌고 Python 연결 타임아웃됨(겪음). 빌드 출력 경로는 항상 `Build\Predator-Prey.exe`. 포트충돌(5005) 시 이전 python/Predator-Prey.exe 종료 후 재시도
- 환경 상수: 사슴 obs72/호랑이 obs50, action continuous2(+불필요 discrete1은 train.py가 더미처리), 에피소드 30초, DecisionPeriod5×fixedDelta0.02=1step≈0.1초(30초≈300step)

### 16.3 발표 덱 (`presentation/slides.html`)
- frontend-slides 스킬로 제작. **단일 HTML, 라이트(흰) 테마 + 코드만 다크 IDE**, 유튜브 모션그래픽 느낌
- 기능: F=풀스크린, ←→ 네비+코드/단계 워크스루, E 인라인편집(localStorage+Ctrl+S 내보내기). 진행바/점/번호/세부타이틀 다 제거(미니멀)
- 흐름(slides.md 기반): 타이틀(22100077 김도경) → RL 소개(RL→Reinforcement Learning 타이포 모핑 + 강아지 비유 dog1/dog2) → 동기 → 레퍼런스(Sutton&Barto·PPO·GAE 사진 3개) → predator&prey(3D 모델, 카드없이 배경회전) → **The chase(three.js 3D 씬, 45°뷰, 녹색바닥, 호랑이가 사슴 추격→잡으면 리셋)** → 환경(시야콘 SVG) → 보상함수 개념 → 우리 보상설계(30초 제약) → Actor&Critic → Two brains(멀티에이전트) → 코드 워크스루(networks/ppo/gae/train) → 결과(학습곡선·영상) → 마무리
- 3D: UnityGLTF로 Deer_001/Tiger_001 프리팹→glb(텍스처 임베드) → `presentation/assets/`. three.js+model-viewer는 **CDN(인터넷) + http 서버 필요**(file:// 불가). 서버: `cd C:\dev\mlgents_project; python -m http.server 8000` → `http://localhost:8000/presentation/slides.html`
- 남은 placeholder: 유튜브 썸네일(슬3), 학습 단계별 영상(결과 슬라이드) — play.py 녹화 후 채우기
- 이미지: presentation/images/ (dog1·dog2·rl-textbook·ppo·GAE)

### 16.4 첫 실험 — L2 weight decay
- baseline(WD=0) vs **L2(WD=1e-3)**, 동일 v3빌드·2000 iter·단일변수. 실험은 `runs/l2wd_1e3/`에 분리저장(baseline 보존)
- **결과**: L2는 보상(성능) 거의 안 바꿈, **탐험(엔트로피)을 억제 — 특히 호랑이**(엔트로피 baseline~2.65→L2~2.3 급락; 사슴은 둘 다 2.8→3.8 거의 동일). 해석: L2가 log_std를 0으로 당김 → 사슴은 예측불가성 보상압력이 강해 이겨냄, 호랑이는 약해 L2가 이김 → 비대칭. 그래프 plots/cmp_baseline_vs_l2.png

### 16.5 측정/평가 방법론 (실험 비교의 핵심)
- 보상은 적대적=zero-sum이라 "둘 다 잘됨" 판단 불가 → **task지표(생존시간·사냥수)로 성능 판정**
- 공정비교: 고정상대(frozen opponent) + 여러 seed 평균±표준편차 + 같은 step예산 + deterministic 평가
- EcosystemManager.cs:146이 이미 SurvivalTime을 StatsSideChannel로 전송 중 → train.py에서 읽어 기록 가능(재빌드X)

### 16.6 다음 세션 후보
1. **WD 스윕**(1e-4/1e-2) dose-response, 또는 dropout 실험(train/eval 주의)
2. **eval.py** — deterministic N에피소드 → 생존시간·사냥수 측정 → 보상 아닌 진짜 성능 비교
3. 발표 영상 촬영(play.py --tag 단계별 → assets/ → 슬라이드 video 교체) + 유튜브 썸네일
4. L2 결과를 덱 결과 슬라이드로 추가
5. PPO 건강지표(KL·clip_fraction·explained_variance) 로깅 추가
