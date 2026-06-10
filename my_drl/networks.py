"""
networks.py — 옵션 B 2단계: 신경망 직접 설계 (수업 핵심)

연속 행동 강화학습용 Actor-Critic 신경망.
  - MLPActor  (정책망): 상태 -> 행동의 확률분포(가우시안). "어떻게 움직일까?"
  - MLPCritic (가치망): 상태 -> 가치(스칼라).        "이 상황 얼마나 좋아?"

verify_env.py로 확정한 차원:
  Deer  obs_dim = 72 (ray 66 + vector 6)
  Tiger obs_dim = 50 (ray 44 + vector 6)
  공통  action_dim = 2 (move, turn / 연속, -1~1)
"""
import torch
import torch.nn as nn
from torch.distributions import Normal


def layer_init(layer, std=2.0 ** 0.5, bias=0.0):
    """직교(orthogonal) 초기화 — PPO 표준. 학습 초반 안정화에 도움."""
    nn.init.orthogonal_(layer.weight, std)
    nn.init.constant_(layer.bias, bias)
    return layer


class MLPActor(nn.Module):
    """
    정책망(Actor). 상태를 받아 '연속 행동의 확률분포'를 만든다.

    왜 분포인가? 행동을 하나로 딱 정하지 않고 '평균 주변에서 샘플'하면
    탐험(exploration)이 생긴다. 가우시안 분포는 행동축마다:
      - mean    : 신경망이 상태로부터 계산 (어디로 갈지)
      - log_std : 상태와 무관한 학습 파라미터 (얼마나 무작위로 흔들지)
    """
    def __init__(self, obs_dim, action_dim, hidden=256):
        super().__init__()
        self.backbone = nn.Sequential(
            layer_init(nn.Linear(obs_dim, hidden)), nn.Tanh(),
            layer_init(nn.Linear(hidden, hidden)), nn.Tanh(),
        )
        # 행동 평균 head — 작은 std로 초기화해 초반 출력을 작게(안정)
        self.mean_head = layer_init(nn.Linear(hidden, action_dim), std=0.01)
        # 로그표준편차 — 학습되는 파라미터 (exp 하면 항상 양수 std)
        self.log_std = nn.Parameter(torch.zeros(action_dim))

    def _distribution(self, obs):
        h = self.backbone(obs)
        mean = self.mean_head(h)
        std = torch.exp(self.log_std)                   # log_std -> std
        return Normal(mean, std)                        # 가우시안 분포

    def get_action(self, obs):
        """rollout 수집용: 분포에서 행동을 '샘플'하고 log_prob/entropy 반환."""
        dist = self._distribution(obs)
        action = dist.sample()                          # 확률적 샘플 (탐험)
        log_prob = dist.log_prob(action).sum(-1)        # 행동축 독립 가정 -> 합
        entropy = dist.entropy().sum(-1)
        return action, log_prob, entropy

    def evaluate_actions(self, obs, action):
        """PPO 업데이트용: 이미 한 행동을 '현재 정책'으로 재평가."""
        dist = self._distribution(obs)
        log_prob = dist.log_prob(action).sum(-1)
        entropy = dist.entropy().sum(-1)
        return log_prob, entropy

    @torch.no_grad()
    def act_deterministic(self, obs):
        """시연/평가용: 샘플(탐험) 없이 분포의 평균 = 가장 가능성 높은 행동."""
        return self._distribution(obs).mean


class MLPCritic(nn.Module):
    """
    가치망(Critic). 이 상태에서 '앞으로 받을 보상의 기대값'을 스칼라로 추정.

    왜 필요한가? '이 행동이 평균보다 얼마나 좋았나(advantage)'를 계산하려면
    기준선(baseline)이 필요하다. Critic이 그 기준선을 제공해 학습을 안정화한다.
    """
    def __init__(self, obs_dim, hidden=256, dropout=0.0):
        super().__init__()
        # dropout = 가치망 정규화 실험용 (0=off). Actor엔 넣지 않음(PPO ratio 왜곡 방지).
        # dropout>0 일 때만 Dropout 층 삽입 → dropout=0 체크포인트와 층 인덱스가 같아 호환됨.
        layers = [layer_init(nn.Linear(obs_dim, hidden)), nn.Tanh()]
        if dropout > 0:
            layers.append(nn.Dropout(dropout))
        layers += [layer_init(nn.Linear(hidden, hidden)), nn.Tanh()]
        if dropout > 0:
            layers.append(nn.Dropout(dropout))
        layers.append(layer_init(nn.Linear(hidden, 1), std=1.0))
        self.net = nn.Sequential(*layers)

    def forward(self, obs):
        return self.net(obs).squeeze(-1)                # (배치,1) -> (배치,)


# ── self-test: 이 파일을 직접 실행하면 더미 입력으로 동작 확인 ──
if __name__ == "__main__":
    torch.manual_seed(0)
    for name, obs_dim in [("Deer", 72), ("Tiger", 50)]:
        actor = MLPActor(obs_dim, action_dim=2)
        critic = MLPCritic(obs_dim)
        dummy = torch.randn(6, obs_dim)                 # 6 agents 가정

        action, logp, ent = actor.get_action(dummy)
        value = critic(dummy)

        print(f"[{name}] obs_dim={obs_dim}")
        print(f"   action  {tuple(action.shape)}   (6 agents x 2 actions)")
        print(f"   log_prob{tuple(logp.shape)}   entropy {tuple(ent.shape)}   "
              f"value {tuple(value.shape)}")
        n_actor = sum(p.numel() for p in actor.parameters())
        n_critic = sum(p.numel() for p in critic.parameters())
        print(f"   파라미터 수: actor={n_actor:,}, critic={n_critic:,}")
    print("\n[OK] networks.py 동작 확인")
