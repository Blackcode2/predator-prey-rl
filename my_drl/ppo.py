"""
ppo.py — 옵션 B 4단계: PPO 학습 알고리즘 (업데이트 규칙)

buffer에 모은 경험으로 Actor/Critic 신경망을 실제로 '고치는' 부분.

PPO의 핵심 아이디어 (Proximal = '근접'):
  정책을 한 번에 너무 크게 바꾸면 학습이 망가진다.
  그래서 '예전 정책 대비 확률 변화 비율(ratio)'을 [1-ε, 1+ε]로
  잘라내어(clip), 조금씩만 업데이트한다.
"""
import torch
import torch.nn as nn
from networks import MLPActor, MLPCritic


class PPOAgent:
    """한 brain(예: 사슴)의 Actor+Critic+옵티마이저+PPO 업데이트를 묶음."""

    def __init__(self, obs_dim, action_dim, hidden=256,
                 lr=3e-4, clip_eps=0.2, vf_coef=0.5, ent_coef=0.01,
                 update_epochs=4, minibatch_size=256, max_grad_norm=0.5,
                 weight_decay=0.0, dropout=0.0, device="cpu"):
        self.actor = MLPActor(obs_dim, action_dim, hidden).to(device)            # 정책: dropout 없음
        self.critic = MLPCritic(obs_dim, hidden, dropout=dropout).to(device)     # 가치: dropout 적용
        # actor·critic 파라미터를 하나의 옵티마이저로 함께 학습
        # weight_decay = L2 정규화 (0=off, 실험용)
        self.optimizer = torch.optim.Adam(
            list(self.actor.parameters()) + list(self.critic.parameters()),
            lr=lr, weight_decay=weight_decay
        )
        self.clip_eps = clip_eps          # 정책 변화 제한 폭 ε
        self.vf_coef = vf_coef            # 가치 손실 가중치
        self.ent_coef = ent_coef          # 엔트로피(탐험) 보너스 가중치
        self.update_epochs = update_epochs  # 같은 데이터 재사용 횟수
        self.minibatch_size = minibatch_size
        self.max_grad_norm = max_grad_norm
        self.device = device

    @torch.no_grad()
    def act(self, obs):
        """rollout 수집용: 행동 샘플 + log_prob + value 한 번에."""
        action, log_prob, _ = self.actor.get_action(obs)
        value = self.critic(obs)
        return action, log_prob, value

    @torch.no_grad()
    def get_value(self, obs):
        """rollout 끝에서 '마지막 상태의 가치'(GAE 부트스트랩용)."""
        return self.critic(obs)

    @torch.no_grad()
    def act_eval(self, obs):
        """시연/추론용: 탐험 없이 평균 행동만 (play.py 영상 촬영용)."""
        return self.actor.act_deterministic(obs)

    def update(self, batch):
        """
        PPO 업데이트: 미니배치 × 여러 epoch 반복.
        batch: flat 텐서 dict {obs, actions, logprobs, advantages, returns}
               (단일 환경이면 buffer에서, multi-agent면 train.py에서 만들어 전달)
        """
        N = batch["obs"].shape[0]
        # advantage 정규화 (평균0, 표준편차1) → 학습 안정
        adv_all = batch["advantages"]
        adv_all = (adv_all - adv_all.mean()) / (adv_all.std() + 1e-8)

        stats = {"policy_loss": 0.0, "value_loss": 0.0, "entropy": 0.0, "n": 0}

        for _ in range(self.update_epochs):
            idx = torch.randperm(N, device=self.device)
            for start in range(0, N, self.minibatch_size):
                mb_idx = idx[start:start + self.minibatch_size]
                obs = batch["obs"][mb_idx]
                actions = batch["actions"][mb_idx]
                old_logprobs = batch["logprobs"][mb_idx]
                advantages = adv_all[mb_idx]
                returns = batch["returns"][mb_idx]

                # 현재(업데이트 중인) 정책으로 '예전 행동'을 재평가
                new_logprobs, entropy = self.actor.evaluate_actions(obs, actions)
                new_values = self.critic(obs)

                # ── 1) 정책 손실 (PPO clip) ──
                # ratio = 새 정책에서의 확률 / 옛 정책에서의 확률
                ratio = torch.exp(new_logprobs - old_logprobs)
                surr1 = ratio * advantages
                surr2 = torch.clamp(ratio, 1 - self.clip_eps, 1 + self.clip_eps) * advantages
                # 둘 중 작은 쪽 → '너무 큰 변화'를 막음. 부호(-)는 최대화를 최소화로
                policy_loss = -torch.min(surr1, surr2).mean()

                # ── 2) 가치 손실 (Critic이 return을 맞추도록) ──
                value_loss = ((new_values - returns) ** 2).mean()

                # ── 3) 엔트로피 보너스 (탐험 유지 → 너무 빨리 확신 X) ──
                entropy_loss = -entropy.mean()

                # 세 손실을 합쳐 한 번에 최적화
                loss = policy_loss + self.vf_coef * value_loss + self.ent_coef * entropy_loss

                self.optimizer.zero_grad()
                loss.backward()
                # gradient 폭발 방지 (clip)
                nn.utils.clip_grad_norm_(
                    list(self.actor.parameters()) + list(self.critic.parameters()),
                    self.max_grad_norm)
                self.optimizer.step()

                stats["policy_loss"] += policy_loss.item()
                stats["value_loss"] += value_loss.item()
                stats["entropy"] += entropy.mean().item()
                stats["n"] += 1

        n = max(1, stats["n"])
        return {
            "policy_loss": stats["policy_loss"] / n,
            "value_loss": stats["value_loss"] / n,
            "entropy": stats["entropy"] / n,
        }

    # ── 모델 저장/로드 ──
    def save(self, path):
        """Actor·Critic·옵티마이저 상태를 한 파일(.pt)로 저장."""
        torch.save({
            "actor": self.actor.state_dict(),
            "critic": self.critic.state_dict(),
            "optimizer": self.optimizer.state_dict(),
        }, path)

    def load(self, path):
        """저장된 상태를 불러옴 (이어학습/추론용)."""
        ckpt = torch.load(path, map_location=self.device)
        self.actor.load_state_dict(ckpt["actor"])
        self.critic.load_state_dict(ckpt["critic"])
        self.optimizer.load_state_dict(ckpt["optimizer"])


# ── self-test: networks + buffer + ppo 전체 파이프라인 1회 검증 ──
if __name__ == "__main__":
    from buffer import RolloutBuffer
    torch.manual_seed(0)

    obs_dim, action_dim, n_steps, n_agents = 72, 2, 16, 6
    agent = PPOAgent(obs_dim, action_dim, minibatch_size=32)
    buf = RolloutBuffer(n_steps, n_agents, obs_dim, action_dim)

    # 가짜 rollout 수집
    obs = torch.randn(n_agents, obs_dim)
    for t in range(n_steps):
        action, logp, value = agent.act(obs)
        reward = torch.rand(n_agents)
        done = (torch.rand(n_agents) < 0.1).float()
        buf.add(obs, action, logp, reward, value, done)
        obs = torch.randn(n_agents, obs_dim)  # 다음 상태

    # GAE 계산 후, buffer 텐서를 flat batch로 만들어 PPO 업데이트
    last_value = agent.get_value(obs)
    buf.compute_gae(last_value, torch.zeros(n_agents))
    batch = {
        "obs": buf.obs.reshape(-1, obs_dim),
        "actions": buf.actions.reshape(-1, action_dim),
        "logprobs": buf.logprobs.reshape(-1),
        "advantages": buf.advantages.reshape(-1),
        "returns": buf.returns.reshape(-1),
    }
    stats = agent.update(batch)

    print("전체 파이프라인 1회 통과 (뇌 → 경험노트 → PPO 업데이트)")
    print(f"  policy_loss = {stats['policy_loss']:+.4f}")
    print(f"  value_loss  = {stats['value_loss']:+.4f}")
    print(f"  entropy     = {stats['entropy']:+.4f}")
    print("\n[OK] ppo.py 동작 확인")
