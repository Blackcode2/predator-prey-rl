"""
train.py — 옵션 B 5단계: 전체 학습 루프 (Unity 연결)

지금까지 만든 부품을 모두 연결해 실제 학습을 돌린다:
  networks.py (Actor/Critic) + GAE(buffer 개념) + ppo.py (업데이트)
  + mlagents_envs (Unity 통신)

ML-Agents 환경의 까다로운 3가지를 처리:
  1) Deer/Tiger 두 brain 동시 학습 (각자 PPOAgent)
  2) 보상 타이밍: ML-Agents는 '행동의 보상'이 다음 step에 도착
     → agent_id별 pending에 보관했다가 다음 step에 결합
  3) 동적 agent: 사슴이 잡히면 사라짐 → agent_id로 추적

실행:
  conda activate mlagents
  cd C:\dev\mlgents_project\my_drl
  python train.py
  # 빠른 스모크 테스트:  $env:ITERS=2; $env:ROLLOUT=300; python train.py
"""
import os
import csv
import time
import numpy as np
import torch
from collections import defaultdict
from mlagents_envs.environment import UnityEnvironment
from mlagents_envs.base_env import ActionTuple
from mlagents_envs.side_channel.stats_side_channel import StatsSideChannel
from ppo import PPOAgent

BUILD_PATH = r"C:\dev\Unity\Predator-Prey\Build\Predator-Prey.exe"

# 저장 위치 (이 파일이 있는 폴더 기준 → 어디서 실행해도 동일)
BASE = os.path.dirname(os.path.abspath(__file__))
RUN = os.environ.get("RUN", "").strip()          # 실험 이름. 있으면 runs/<RUN>/에 저장(baseline 보존)
_ROOT = os.path.join(BASE, "runs", RUN) if RUN else BASE
CKPT_DIR = os.path.join(_ROOT, "checkpoints")
SNAP_DIR = os.path.join(CKPT_DIR, "snapshots")   # 단계별 스냅샷 (발표 영상 비교용)
LOG_DIR = os.path.join(_ROOT, "logs")

# 하이퍼파라미터 (환경변수로 오버라이드 가능 → 스모크 테스트용)
TOTAL_ITERATIONS = int(os.environ.get("ITERS", 200))    # 학습 반복 횟수
ROLLOUT_STEPS = int(os.environ.get("ROLLOUT", 1000))    # 반복당 모을 환경 step 수
SAVE_EVERY = int(os.environ.get("SAVE_EVERY", 20))      # N iter마다 체크포인트 저장
RESUME = os.environ.get("RESUME", "1") == "1"           # 기존 체크포인트 있으면 이어학습
WEIGHT_DECAY = float(os.environ.get("WD", 0.0))         # L2 정규화 실험용 (0=off)
DROPOUT = float(os.environ.get("DROPOUT", 0.0))        # Critic dropout 실험용 (0=off)
GAMMA = 0.99
LAM = 0.95
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def safe_name(behavior_name):
    """ML-Agents brain 이름(예: 'Deer?team=0')을 파일명용으로 정리."""
    return behavior_name.split("?")[0].replace("=", "_").replace("/", "_") or "agent"


def concat_obs(obs_list):
    """ML-Agents의 여러 센서 obs(ray + vector)를 하나로 합침 → (n_agents, obs_dim)."""
    return np.concatenate(obs_list, axis=1)


def compute_gae(rewards, values, dones, last_value, gamma, lam):
    """한 agent의 trajectory에 GAE 적용 (buffer.py와 동일한 공식)."""
    T = len(rewards)
    adv = np.zeros(T, dtype=np.float32)
    last_gae = 0.0
    for t in reversed(range(T)):
        next_value = last_value if t == T - 1 else values[t + 1]
        next_nonterminal = 1.0 - dones[t]
        delta = rewards[t] + gamma * next_value * next_nonterminal - values[t]
        last_gae = delta + gamma * lam * next_nonterminal * last_gae
        adv[t] = last_gae
    returns = adv + values
    return adv, returns


def new_traj():
    return {"obs": [], "act": [], "logp": [], "rew": [], "val": [], "done": []}


def main():
    print(f"학습 시작 (device={DEVICE}, iters={TOTAL_ITERATIONS}, rollout={ROLLOUT_STEPS}, "
          f"RUN={RUN or '(baseline)'}, WD={WEIGHT_DECAY}, DROPOUT={DROPOUT})")
    # StatsSideChannel 등록 → Unity가 보내는 통계 메시지를 소비 (미등록 시 WARNING 폭주)
    stats_channel = StatsSideChannel()
    env = UnityEnvironment(file_name=BUILD_PATH, no_graphics=True, seed=1, timeout_wait=120,
                           side_channels=[stats_channel])
    env.reset()

    behavior_names = list(env.behavior_specs.keys())
    agents = {}
    for name in behavior_names:
        spec = env.behavior_specs[name]
        obs_dim = sum(int(np.prod(o.shape)) for o in spec.observation_specs)
        act_dim = spec.action_spec.continuous_size
        agents[name] = PPOAgent(obs_dim, act_dim, device=DEVICE, weight_decay=WEIGHT_DECAY, dropout=DROPOUT)
        print(f"  {name}: obs_dim={obs_dim}, act_dim={act_dim}")

    # ── 저장 폴더 준비 + 이어학습(resume) ──
    os.makedirs(CKPT_DIR, exist_ok=True)
    os.makedirs(SNAP_DIR, exist_ok=True)
    os.makedirs(LOG_DIR, exist_ok=True)
    for name in behavior_names:
        ckpt_path = os.path.join(CKPT_DIR, f"{safe_name(name)}.pt")
        if RESUME and os.path.exists(ckpt_path):
            agents[name].load(ckpt_path)
            print(f"  [resume] {name} ← {os.path.basename(ckpt_path)}")

    # ── CSV 로그 (보고서용 학습곡선 데이터) ──
    log_path = os.path.join(LOG_DIR, "train_log.csv")
    log_is_new = not os.path.exists(log_path)
    # 이어학습 시 iteration 번호를 CSV 마지막 다음부터 연속 (곡선이 끊기지 않게)
    start_iter = 1
    if RESUME and not log_is_new:
        with open(log_path, encoding="utf-8") as f:
            rows = list(csv.reader(f))
        if len(rows) > 1 and rows[-1] and rows[-1][0].isdigit():
            start_iter = int(rows[-1][0]) + 1
    log_file = open(log_path, "a", newline="", encoding="utf-8")
    log_writer = csv.writer(log_file)
    if log_is_new:
        header = ["iteration"]
        for name in behavior_names:
            s = safe_name(name)
            header += [f"{s}_n", f"{s}_ret", f"{s}_entropy", f"{s}_ploss", f"{s}_vloss"]
        log_writer.writerow(header)
        log_file.flush()
    end_iter = start_iter + TOTAL_ITERATIONS - 1
    print(f"  로그: {log_path}  (이번 세션 iter {start_iter}~{end_iter})")

    t_start = time.time()
    for iteration in range(start_iter, end_iter + 1):
        # brain별 수집: agent_id -> trajectory
        traj = {name: defaultdict(new_traj) for name in behavior_names}
        # agent_id -> 직전 행동 (obs, act, logp, val) — 보상이 다음 step에 오므로 보관
        pending = {name: {} for name in behavior_names}
        steps = 0

        # ── rollout 수집 ──
        while steps < ROLLOUT_STEPS:
            for name in behavior_names:
                ds, ts = env.get_steps(name)

                # (1) 종료된 agent: 직전 행동의 결과를 done=1로 마무리
                if len(ts) > 0:
                    for i, aid in enumerate(ts.agent_id):
                        if aid in pending[name]:
                            o, a, lp, v = pending[name].pop(aid)
                            tr = traj[name][aid]
                            tr["obs"].append(o); tr["act"].append(a); tr["logp"].append(lp)
                            tr["val"].append(v); tr["rew"].append(ts.reward[i]); tr["done"].append(1.0)

                # (2) 행동할 agent: 직전 결과(done=0) 기록 후 새 행동 결정
                if len(ds) > 0:
                    obs_d = concat_obs(ds.obs)
                    for i, aid in enumerate(ds.agent_id):
                        if aid in pending[name]:
                            o, a, lp, v = pending[name].pop(aid)
                            tr = traj[name][aid]
                            tr["obs"].append(o); tr["act"].append(a); tr["logp"].append(lp)
                            tr["val"].append(v); tr["rew"].append(ds.reward[i]); tr["done"].append(0.0)

                    # 정책으로 새 행동 결정
                    obs_t = torch.as_tensor(obs_d, dtype=torch.float32, device=DEVICE)
                    action, logp, value = agents[name].act(obs_t)
                    a_np = action.cpu().numpy().astype(np.float32)
                    lp_np = logp.cpu().numpy()
                    v_np = value.cpu().numpy()

                    # 액션 전송 (불필요한 discrete 분기는 0으로 더미)
                    spec_a = env.behavior_specs[name].action_spec
                    if spec_a.discrete_size > 0:
                        disc = np.zeros((len(ds), spec_a.discrete_size), dtype=np.int32)
                        env.set_actions(name, ActionTuple(continuous=a_np, discrete=disc))
                    else:
                        env.set_actions(name, ActionTuple(continuous=a_np))

                    # 보상은 다음 step에 오므로 pending에 보관
                    for i, aid in enumerate(ds.agent_id):
                        pending[name][aid] = (obs_d[i], a_np[i], lp_np[i], v_np[i])

                    steps += len(ds)

            env.step()

        # ── 각 brain 학습 ──
        log = {}
        for name in behavior_names:
            all_obs, all_act, all_logp, all_adv, all_ret = [], [], [], [], []
            for aid, tr in traj[name].items():
                if len(tr["rew"]) == 0:
                    continue
                rewards = np.array(tr["rew"], dtype=np.float32)
                values = np.array(tr["val"], dtype=np.float32)
                dones = np.array(tr["done"], dtype=np.float32)
                # rollout 중간에 잘린 trajectory 끝은 0으로 부트스트랩 (단순화)
                adv, ret = compute_gae(rewards, values, dones, 0.0, GAMMA, LAM)
                all_obs.append(np.array(tr["obs"], dtype=np.float32))
                all_act.append(np.array(tr["act"], dtype=np.float32))
                all_logp.append(np.array(tr["logp"], dtype=np.float32))
                all_adv.append(adv); all_ret.append(ret)

            if not all_obs:
                continue

            batch = {
                "obs": torch.as_tensor(np.concatenate(all_obs), device=DEVICE),
                "actions": torch.as_tensor(np.concatenate(all_act), device=DEVICE),
                "logprobs": torch.as_tensor(np.concatenate(all_logp), device=DEVICE),
                "advantages": torch.as_tensor(np.concatenate(all_adv), device=DEVICE),
                "returns": torch.as_tensor(np.concatenate(all_ret), device=DEVICE),
            }
            stats = agents[name].update(batch)
            ret_mean = float(np.concatenate(all_ret).mean())
            log[name] = (stats, batch["obs"].shape[0], ret_mean)

        # ── 콘솔 로깅 ──
        elapsed = time.time() - t_start
        msg = f"[Iter {iteration:4d}/{end_iter} | {elapsed:5.0f}s] "
        for name in behavior_names:
            if name in log:
                s, n, ret = log[name]
                short = name.split("?")[0]
                msg += f"{short}(n={n}, ret={ret:+.3f}, ent={s['entropy']:.2f}, "
                msg += f"ploss={s['policy_loss']:+.3f}) "
        print(msg, flush=True)

        # ── CSV 로깅 ──
        row = [iteration]
        for name in behavior_names:
            if name in log:
                s, n, ret = log[name]
                row += [n, f"{ret:.4f}", f"{s['entropy']:.4f}",
                        f"{s['policy_loss']:.4f}", f"{s['value_loss']:.4f}"]
            else:
                row += ["", "", "", "", ""]
        log_writer.writerow(row)
        log_file.flush()

        # ── 체크포인트 저장 ──
        if iteration % SAVE_EVERY == 0 or iteration == end_iter:
            for name in behavior_names:
                sn = safe_name(name)
                # 최신본: 덮어쓰기 (RESUME 이어학습용)
                agents[name].save(os.path.join(CKPT_DIR, f"{sn}.pt"))
                # 단계별 스냅샷: iter 번호 박아 보존 (play.py로 학습 발전 비교 촬영)
                agents[name].save(os.path.join(SNAP_DIR, f"{sn}_iter{iteration:04d}.pt"))
            print(f"  [saved] latest + snapshot(iter{iteration:04d}) @ {CKPT_DIR}")

    log_file.close()
    env.close()
    total = time.time() - t_start
    print(f"학습 종료. 총 {total:.0f}s ({total/TOTAL_ITERATIONS:.1f}s/iter)")


if __name__ == "__main__":
    main()
