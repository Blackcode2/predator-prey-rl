"""
play.py — 학습한 체크포인트를 Unity 화면에서 재생 (발표 영상 촬영용)

headless로 학습해 저장한 단계별 스냅샷(checkpoints/snapshots/*.pt)을
불러와 Unity를 '화면 켜고'(no_graphics=False) 돌린다.
탐험(샘플링) 없이 '평균 행동'만 사용해 그 단계의 실력을 깔끔하게 보여준다.

학습 발전 비교 영상 만드는 법:
  python play.py --tag iter0020   # 초반: 호랑이가 헤맴
  python play.py --tag iter0100   # 중반: 어느정도 추적
  python play.py --tag iter0200   # 후반: 능숙하게 사냥
각각 화면 녹화 → 발표에서 나란히 비교

사용:
  conda activate mlagents
  cd C:\dev\mlgents_project\my_drl
  python play.py                       # 최신 모델, Ctrl+C로 종료
  python play.py --tag iter0200        # 특정 스냅샷
  python play.py --steps 3000          # 3000 step 후 자동 종료
"""
import os
import argparse
import numpy as np
import torch
from mlagents_envs.environment import UnityEnvironment
from mlagents_envs.base_env import ActionTuple
from mlagents_envs.side_channel.stats_side_channel import StatsSideChannel
from mlagents_envs.side_channel.engine_configuration_channel import EngineConfigurationChannel
from mlagents_envs.exception import UnityCommunicatorStoppedException
from ppo import PPOAgent
# train.py의 경로/유틸 재사용 (import만으로는 학습이 돌지 않음 — main()은 __main__ 가드 안)
from train import BUILD_PATH, CKPT_DIR, SNAP_DIR, concat_obs, safe_name

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def resolve_ckpt(name, tag):
    """tag가 있으면 snapshots/<name>_<tag>.pt, 없으면 최신 checkpoints/<name>.pt."""
    sn = safe_name(name)
    if tag:
        return os.path.join(SNAP_DIR, f"{sn}_{tag}.pt")
    return os.path.join(CKPT_DIR, f"{sn}.pt")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="",
                    help="스냅샷 태그 (예: iter0020). 비우면 최신 모델 사용")
    ap.add_argument("--steps", type=int, default=0,
                    help="실행할 step 수. 0이면 무한 (Ctrl+C로 종료)")
    ap.add_argument("--speed", type=float, default=1.0,
                    help="재생 속도 (1.0=실시간, 0.5=슬로모, 2.0=빠르게)")
    ap.add_argument("--width", type=int, default=1280, help="창 너비 (예: 1920)")
    ap.add_argument("--height", type=int, default=720, help="창 높이 (예: 1080)")
    ap.add_argument("--wait", action="store_true",
                    help="첫 장면에서 멈춰 대기 → 키 입력하면 재생 시작 (녹화 준비용)")
    ap.add_argument("--random", action="store_true",
                    help="체크포인트 없이 '학습 전 랜덤 가중치'로 재생 (완전 초기 상태)")
    ap.add_argument("--sample", action="store_true",
                    help="평균 대신 '탐험 샘플'로 행동 (학습 전 랜덤성을 보고 싶을 때)")
    args = ap.parse_args()

    _mode = "랜덤(학습 전)" if args.random else ("최신" if not args.tag else args.tag)
    print(f"재생 시작 (device={DEVICE}, model={_mode}, speed={args.speed}x, action={'sample' if args.sample else 'mean'})")
    # no_graphics=False → Unity 창이 떠서 눈으로 보고 화면 녹화 가능
    stats_channel = StatsSideChannel()
    engine_channel = EngineConfigurationChannel()
    env = UnityEnvironment(file_name=BUILD_PATH, no_graphics=False, seed=1, timeout_wait=120,
                           side_channels=[stats_channel, engine_channel])
    # 재생 속도/창 크기 설정 (녹화용: time_scale=1.0이면 실시간)
    engine_channel.set_configuration_parameters(
        width=args.width, height=args.height, time_scale=args.speed, target_frame_rate=60)
    env.reset()

    behavior_names = list(env.behavior_specs.keys())
    agents = {}
    for name in behavior_names:
        spec = env.behavior_specs[name]
        obs_dim = sum(int(np.prod(o.shape)) for o in spec.observation_specs)
        act_dim = spec.action_spec.continuous_size
        ag = PPOAgent(obs_dim, act_dim, device=DEVICE)
        if args.random:
            print(f"  {name} ← (학습 전 랜덤 가중치, obs={obs_dim})")
        else:
            path = resolve_ckpt(name, args.tag)
            if not os.path.exists(path):
                env.close()
                raise FileNotFoundError(f"체크포인트 없음: {path}\n(먼저 train.py로 학습하세요)")
            ag.load(path)
            print(f"  {name} ← {os.path.basename(path)} (obs={obs_dim})")
        ag.actor.eval(); ag.critic.eval()   # eval 모드 (dropout 등 비활성)
        agents[name] = ag

    # 녹화 준비: Unity 창이 첫 프레임에서 멈춘 채 대기 → OBS 녹화 시작 후 키 입력
    if args.wait:
        print("\n▶ Unity 창이 첫 장면에서 대기 중입니다.")
        print("  OBS 녹화를 시작한 뒤, 이 콘솔 창에서 아무 키나 누르면 재생이 시작됩니다...")
        try:
            import msvcrt
            msvcrt.getch()          # Windows: 아무 키나 (스페이스 포함) 한 번
        except Exception:
            input()                 # 그 외 환경: Enter
        print("재생 시작!")

    steps = 0
    try:
        while args.steps <= 0 or steps < args.steps:
            for name in behavior_names:
                ds, ts = env.get_steps(name)
                if len(ds) == 0:
                    continue
                obs = torch.as_tensor(concat_obs(ds.obs), dtype=torch.float32, device=DEVICE)
                if args.sample:
                    a_np = agents[name].act(obs)[0].cpu().numpy().astype(np.float32)    # 탐험 샘플 (랜덤성 보임)
                else:
                    a_np = agents[name].act_eval(obs).cpu().numpy().astype(np.float32)  # 평균 (깔끔)
                spec_a = env.behavior_specs[name].action_spec
                if spec_a.discrete_size > 0:
                    disc = np.zeros((len(ds), spec_a.discrete_size), dtype=np.int32)
                    env.set_actions(name, ActionTuple(continuous=a_np, discrete=disc))
                else:
                    env.set_actions(name, ActionTuple(continuous=a_np))
            env.step()
            steps += 1
    except KeyboardInterrupt:
        print("\n사용자 중단 (Ctrl+C).")
    except UnityCommunicatorStoppedException:
        print("\nUnity 창이 닫혔습니다 — 종료합니다.")
    finally:
        try:
            env.close()
        except Exception:
            pass
        print(f"재생 종료. (총 {steps} step)")


if __name__ == "__main__":
    main()
