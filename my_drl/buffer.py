"""
buffer.py — 옵션 B 3단계: 경험 저장 + advantage 계산

강화학습은 '경험을 모아서' 학습한다. 이 버퍼가 하는 일:
  1. rollout 동안 매 step의 경험을 저장
     (상태, 행동, 보상, 가치, log확률, 종료여부)
  2. rollout이 끝나면 GAE로 advantage와 return을 계산
     - advantage: "이 행동이 코치 예상보다 얼마나 좋았나" (Actor 학습용)
     - return:    "실제로 받게 될 누적 보상 추정"      (Critic 학습용)
  3. 학습 시 셔플된 미니배치를 내줌

※ 단순화 가정: agent 수가 rollout 동안 고정. 사슴이 잡혀 비활성화되는
  동적 종료는 done 마스크로 근사 처리하고, 정밀 처리는 train.py에서 다룸.
"""
import torch
import numpy as np


class RolloutBuffer:
    def __init__(self, n_steps, n_agents, obs_dim, action_dim,
                 device="cpu", gamma=0.99, lam=0.95):
        self.n_steps = n_steps          # rollout 길이 (몇 step 모을지)
        self.n_agents = n_agents        # 동시 agent 수 (예: 사슴 6)
        self.device = device
        self.gamma = gamma              # 할인율 (미래 보상을 얼마나 중시)
        self.lam = lam                  # GAE 람다 (편향-분산 절충)

        # (n_steps, n_agents, ...) 모양으로 미리 자리 확보
        self.obs = torch.zeros(n_steps, n_agents, obs_dim, device=device)
        self.actions = torch.zeros(n_steps, n_agents, action_dim, device=device)
        self.logprobs = torch.zeros(n_steps, n_agents, device=device)
        self.rewards = torch.zeros(n_steps, n_agents, device=device)
        self.values = torch.zeros(n_steps, n_agents, device=device)
        self.dones = torch.zeros(n_steps, n_agents, device=device)

        # GAE 계산 결과
        self.advantages = torch.zeros(n_steps, n_agents, device=device)
        self.returns = torch.zeros(n_steps, n_agents, device=device)

        self.ptr = 0                    # 현재 저장 위치

    def add(self, obs, action, logprob, reward, value, done):
        """한 step의 경험을 저장 (각 인자는 n_agents 크기)."""
        t = self.ptr
        self.obs[t] = obs
        self.actions[t] = action
        self.logprobs[t] = logprob
        self.rewards[t] = reward
        self.values[t] = value
        self.dones[t] = done
        self.ptr += 1

    @torch.no_grad()
    def compute_gae(self, last_value, last_done):
        """
        GAE(Generalized Advantage Estimation)로 advantage·return 계산.
        뒤(미래)에서 앞(과거)으로 거슬러 오며 누적한다.

        delta = 보상 + 할인*다음가치 - 현재가치   (한 step의 '예상 대비 차이')
        adv   = delta + 할인*람다*다음adv          (여러 step을 람다로 가중 누적)
        """
        last_gae = 0.0
        for t in reversed(range(self.n_steps)):
            if t == self.n_steps - 1:
                next_value = last_value
                next_nonterminal = 1.0 - last_done
            else:
                next_value = self.values[t + 1]
                next_nonterminal = 1.0 - self.dones[t + 1]

            # done이면 next_nonterminal=0 → 미래 연결이 끊김 (새 episode와 무관)
            delta = self.rewards[t] + self.gamma * next_value * next_nonterminal - self.values[t]
            last_gae = delta + self.gamma * self.lam * next_nonterminal * last_gae
            self.advantages[t] = last_gae

        # return = advantage + value (Critic이 맞춰야 할 학습 목표)
        self.returns = self.advantages + self.values

    def get_minibatches(self, minibatch_size, normalize_adv=True):
        """저장된 경험을 (n_steps*n_agents)로 펴고 셔플해 미니배치로 내줌."""
        N = self.n_steps * self.n_agents
        b_obs = self.obs.reshape(N, -1)
        b_actions = self.actions.reshape(N, -1)
        b_logprobs = self.logprobs.reshape(N)
        b_advantages = self.advantages.reshape(N)
        b_returns = self.returns.reshape(N)
        b_values = self.values.reshape(N)

        # advantage 정규화 → 학습 안정 (평균0, 표준편차1)
        if normalize_adv:
            b_advantages = (b_advantages - b_advantages.mean()) / (b_advantages.std() + 1e-8)

        idx = torch.randperm(N, device=self.device)
        for start in range(0, N, minibatch_size):
            mb = idx[start:start + minibatch_size]
            yield {
                "obs": b_obs[mb],
                "actions": b_actions[mb],
                "logprobs": b_logprobs[mb],
                "advantages": b_advantages[mb],
                "returns": b_returns[mb],
                "values": b_values[mb],
            }

    def reset(self):
        self.ptr = 0


# ── self-test: 더미 데이터로 GAE/미니배치 동작 확인 ──
if __name__ == "__main__":
    torch.manual_seed(0)
    n_steps, n_agents, obs_dim, action_dim = 8, 6, 72, 2
    buf = RolloutBuffer(n_steps, n_agents, obs_dim, action_dim)

    # 가짜 rollout 채우기
    for t in range(n_steps):
        buf.add(
            obs=torch.randn(n_agents, obs_dim),
            action=torch.randn(n_agents, action_dim),
            logprob=torch.randn(n_agents),
            reward=torch.rand(n_agents),                 # 0~1 보상
            value=torch.randn(n_agents),
            done=(torch.rand(n_agents) < 0.1).float(),   # 10% 확률로 종료
        )

    buf.compute_gae(last_value=torch.zeros(n_agents), last_done=torch.zeros(n_agents))
    print(f"advantages shape: {tuple(buf.advantages.shape)}")
    print(f"returns shape:    {tuple(buf.returns.shape)}")
    print(f"advantage 예시 (step0): {buf.advantages[0].tolist()}")

    total = 0
    for mb in buf.get_minibatches(minibatch_size=16):
        total += mb["obs"].shape[0]
        print(f"  미니배치: obs{tuple(mb['obs'].shape)}, "
              f"adv{tuple(mb['advantages'].shape)}, ret{tuple(mb['returns'].shape)}")
    print(f"총 샘플 수: {total} (= {n_steps}x{n_agents} = {n_steps*n_agents})")
    print("\n[OK] buffer.py 동작 확인")
