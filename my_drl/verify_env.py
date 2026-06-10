"""
verify_env.py — 옵션 B 1단계: Unity 환경 연결 검증

목적:
  1. mlagents_envs로 Unity Build에 연결되는지 확인
  2. 각 brain(Deer, Tiger)의 observation / action 구조를 출력
  3. 랜덤 액션으로 몇 step 돌려 데이터(관측·보상) 흐름 확인

여기서 알아낸 obs/action 차원이 다음 단계 networks.py의
정책망 입력/출력 크기가 됩니다. (옵션 B의 출발점)

실행:
  conda activate mlagents
  cd C:\dev\mlgents_project
  python my_drl\verify_env.py
"""
import numpy as np
from mlagents_envs.environment import UnityEnvironment
from mlagents_envs.base_env import ActionTuple

# Unity Build 경로 (학습/검증용 실행 파일)
BUILD_PATH = r"C:\dev\Unity\Predator-Prey\Build\Predator-Prey.exe"
N_STEPS = 50  # 랜덤 액션으로 돌려볼 step 수


def main():
    print("Unity 환경 연결 중... (Build 실행, 수 초 소요)")
    env = UnityEnvironment(
        file_name=BUILD_PATH,
        no_graphics=True,   # 렌더링 끔 → 빠르고 가벼움
        seed=1,
        worker_id=0,
        timeout_wait=120,   # Build 실행 대기 시간 여유있게
    )

    try:
        env.reset()

        # ── 1. 발견된 brain(behavior) 목록 ──
        behavior_names = list(env.behavior_specs.keys())
        print(f"\n=== Behavior(brain) {len(behavior_names)}개 발견 ===")
        for n in behavior_names:
            print(f"  - {n}")

        # ── 2. 각 brain의 관측/행동 구조 분석 ──
        for name in behavior_names:
            spec = env.behavior_specs[name]
            print(f"\n{'=' * 52}")
            print(f"Brain: {name}")
            print(f"{'=' * 52}")

            # 관측(Observation) — 센서가 여러 개면 obs도 여러 개
            print("관측(Observation) specs:")
            total_obs = 0
            for i, obs_spec in enumerate(spec.observation_specs):
                shape = tuple(obs_spec.shape)
                flat = int(np.prod(shape))
                total_obs += flat
                print(f"  [{i}] name='{obs_spec.name}', shape={shape}, flatten={flat}")
            print(f"  -> 총 관측 차원(flatten 합): {total_obs}")

            # 행동(Action)
            a = spec.action_spec
            print("행동(Action) spec:")
            print(f"  continuous_size   = {a.continuous_size}")
            print(f"  discrete_branches = {a.discrete_branches}")

            # 현재 살아있는 agent 수 + 실제 obs 배열 모양
            decision_steps, terminal_steps = env.get_steps(name)
            print(f"agent 수: decision={len(decision_steps)}, terminal={len(terminal_steps)}")
            for i, ob in enumerate(decision_steps.obs):
                # 모양: (agent 수, *관측 shape)
                print(f"  실제 obs[{i}] array shape: {ob.shape}")

        # ── 3. 랜덤 액션으로 step 돌려 데이터 흐름 확인 ──
        print(f"\n{'=' * 52}")
        print(f"랜덤 액션 {N_STEPS} step 실행 (보상 흐름 확인)")
        print(f"{'=' * 52}")

        reward_sum = {name: 0.0 for name in behavior_names}
        for _ in range(N_STEPS):
            for name in behavior_names:
                decision_steps, terminal_steps = env.get_steps(name)
                n_agents = len(decision_steps)
                if n_agents == 0:
                    continue
                spec_a = env.behavior_specs[name].action_spec
                cont_size = spec_a.continuous_size
                disc_size = spec_a.discrete_size  # discrete 분기 개수
                # -1 ~ 1 사이 랜덤 연속 액션
                rand_cont = (np.random.uniform(-1, 1, (n_agents, cont_size)).astype(np.float32)
                             if cont_size > 0 else None)
                if disc_size > 0:
                    # 불필요한 discrete 분기 → 0으로 더미 채움 (Unity에서 추후 제거 권장)
                    rand_disc = np.zeros((n_agents, disc_size), dtype=np.int32)
                    at = ActionTuple(continuous=rand_cont, discrete=rand_disc)
                else:
                    at = ActionTuple(continuous=rand_cont)
                env.set_actions(name, at)
                reward_sum[name] += float(np.sum(decision_steps.reward))
            env.step()

        print("\n누적 보상(랜덤 정책):")
        for name in behavior_names:
            print(f"  {name}: {reward_sum[name]:.3f}")

        print("\n[OK] 연결 검증 성공!")
        print("  -> 'continuous_size' = networks.py 정책망의 출력 크기")
        print("  -> 위 obs shape들 = 정책망의 입력 (여러 개면 합치거나 따로 처리)")

    finally:
        env.close()
        print("환경 종료.")


if __name__ == "__main__":
    main()
