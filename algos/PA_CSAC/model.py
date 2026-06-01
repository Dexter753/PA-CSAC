import copy
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal

from constraint_handler import ConstraintHandler
from shield import shield_action_from_obs_vectorized as _shield_action_from_obs

LOG_STD_MIN = -5.0
LOG_STD_MAX = 2.0

class ProbEmbeddingDiagnostic:
    """概率嵌入层诊断器 - 用于追踪prob_embedding是否真正在学习"""
    
    def __init__(self):
        self.enabled = True
        self.history = {
            'param_change': [],
            'grad_magnitude': [],
            'output_std': [],
        }
        self._initial_params = None
        self._last_params = None
        
    def capture_initial(self, prob_embedding):
        """捕获初始参数"""
        if self._initial_params is None and prob_embedding is not None:
            self._initial_params = {
                n: p.detach().clone().cpu().numpy()
                for n, p in prob_embedding.named_parameters()
            }
            self._last_params = self._initial_params.copy()
            print(f"[DIAG] prob_embedding初始参数已捕获")
    
    def compute_grad_magnitude(self, prob_embedding):
        """计算prob_embedding的梯度幅度"""
        if prob_embedding is None:
            return 0.0
        total_norm = 0.0
        for p in prob_embedding.parameters():
            if p.grad is not None:
                total_norm += p.grad.norm().item() ** 2
        return np.sqrt(total_norm)
    
    def compute_param_change(self, prob_embedding):
        """计算参数变化量"""
        if self._last_params is None or prob_embedding is None:
            return 0.0
        total_change = 0.0
        for n, p in prob_embedding.named_parameters():
            if n in self._last_params:
                change = np.abs(p.detach().cpu().numpy() - self._last_params[n]).mean()
                total_change += change
        return total_change
    
    def update_params(self, prob_embedding):
        """更新最后参数记录"""
        if prob_embedding is not None:
            self._last_params = {
                n: p.detach().clone().cpu().numpy()
                for n, p in prob_embedding.named_parameters()
            }
    
    def record(self, prob_embedding, prob_input, step):
        """记录诊断信息"""
        if not self.enabled or prob_embedding is None:
            return
            
        grad_mag = self.compute_grad_magnitude(prob_embedding)
        param_change = self.compute_param_change(prob_embedding)
        
        with torch.no_grad():
            output = prob_embedding(prob_input)
            output_std = float(output.std().item())
        
        self.history['grad_magnitude'].append(grad_mag)
        self.history['param_change'].append(param_change)
        self.history['output_std'].append(output_std)
        
        self.update_params(prob_embedding)
        
        if step % 500 == 0 and step > 0:
            self._print_report(step)
    
    def _print_report(self, step):
        """打印诊断报告"""
        recent_n = min(10, len(self.history['grad_magnitude']))
        if recent_n == 0:
            return
            
        recent_grad = np.mean(self.history['grad_magnitude'][-recent_n:])
        recent_change = np.mean(self.history['param_change'][-recent_n:])
        recent_std = np.mean(self.history['output_std'][-recent_n:])
        
        print(f"\n{'='*70}")
        print(f"[PROB_EMB_DIAG] Step {step}")
        print(f"{'='*70}")
        print(f"[DIAG] prob_embedding梯度幅度(最近{recent_n}步平均): {recent_grad:.6f}")
        print(f"[DIAG] prob_embedding参数变化(最近{recent_n}步平均): {recent_change:.6f}")
        print(f"[DIAG] prob_embedding输出标准差(最近{recent_n}步平均): {recent_std:.6f}")
        
        if recent_grad < 1e-8:
            print(f"[CRITICAL] prob_embedding几乎没有收到梯度！")
        elif recent_change < 1e-6:
            print(f"[CRITICAL] prob_embedding参数几乎没有变化！")
        elif recent_std < 0.01:
            print(f"[WARNING] prob_embedding输出接近常数！")
        print(f"{'='*70}\n")

def build_mlp(dims, act=nn.ReLU, out_act=nn.Identity):
    layers = []
    for i in range(len(dims) - 1):
        activation = act if i < len(dims) - 2 else out_act
        layer = nn.Linear(dims[i], dims[i + 1])
        # 权重初始化优化：使用 Xavier 初始化提升收敛速度
        nn.init.xavier_uniform_(layer.weight)
        nn.init.constant_(layer.bias, 0)
        layers.append(layer)
        layers.append(activation())
    return nn.Sequential(*layers)

class ProbFeatureEmbedding(nn.Module):
    def __init__(self, in_dim=8, emb_dim=8, hidden_dim=64):
        super().__init__()
        self.embedding = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, emb_dim),
            nn.LayerNorm(emb_dim),
            nn.Tanh()
        )
        for i, m in enumerate(self.embedding.modules()):
            if isinstance(m, nn.Linear):
                gain = 0.3
                nn.init.xavier_uniform_(m.weight, gain=gain)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        emb = self.embedding(x)
        return emb

class Actor(nn.Module):
    def __init__(self, obs_dim, act_dim, act_limit):
        super().__init__()
        self.body = build_mlp([obs_dim, 256, 256, 256], act=nn.ReLU, out_act=nn.ReLU)
        self.mu_head = nn.Linear(256, act_dim)
        self.log_std_head = nn.Linear(256, act_dim)
        
        # 优化：Actor 输出层初始化为较小值，防止训练初期动作过于激进
        nn.init.uniform_(self.mu_head.weight, -3e-3, 3e-3)
        nn.init.uniform_(self.log_std_head.weight, -3e-3, 3e-3)
        
        self.act_limit = float(act_limit)

    def forward(self, obs, deterministic=False, with_logprob=True):
        hidden = self.body(obs)
        mu = self.mu_head(hidden)
        log_std = torch.clamp(self.log_std_head(hidden), LOG_STD_MIN, LOG_STD_MAX)
        std = torch.exp(log_std)
        dist = Normal(mu, std)

        if deterministic:
            action = mu
        else:
            action = dist.rsample()

        logp_pi = None
        if with_logprob:
            logp_pi = dist.log_prob(action).sum(dim=-1, keepdim=True)
            logp_pi -= (2 * (np.log(2) - action - F.softplus(-2 * action))).sum(dim=-1, keepdim=True)

        action = torch.tanh(action)
        return self.act_limit * action, logp_pi

    def act(self, obs, deterministic=False):
        with torch.no_grad():
            a, _ = self.forward(obs, deterministic, False)
            return a

class Critic(nn.Module):
    def __init__(self, obs_dim, act_dim):
        super().__init__()
        self.q = build_mlp([obs_dim + act_dim, 256, 128, 1], act=nn.ReLU, out_act=nn.Tanh)
        self.q_scale = 10.0  # 进一步减小输出缩放，确保Q值稳定

    def forward(self, obs, act):
        q_raw = self.q(torch.cat([obs, act], dim=-1))
        return torch.clamp(q_raw * self.q_scale, -10.0, 10.0)  # 更严格的裁剪范围

class PACSAC:
    """
    PA-CSAC: Constrained SAC (双Q + 成本Q + 约束处理)
    适配 Cloud-PCC 的安全约束学习
    核心改进：使用 ProbFeatureEmbedding 对 8 维概率嵌入进行可学习映射，
    替代 env 中的手工特征工程，使网络能够端到端学习最优概率表征。
    
    约束策略通过 ConstraintHandler 策略模式注入：
    - PenaltyHandler: 固定惩罚权重，约束满足时无惩罚，仅在违反时施加
    - LagrangianHandler: 自适应拉格朗日乘子
    
    组件消融模式：
    - use_cost_constraint=False: 去掉约束 + qc 网络，退化为标准 SAC+shield
    - use_prob_embedding=False: 去掉可学习嵌入层，直接使用原始概率特征
    """
    def __init__(
        self,
        obs_dim,
        act_dim=1,
        act_limit=2.0,
        gamma=0.99,
        tau=0.005,
        alpha=0.2,
        cost_limit=0.08,
        device="cpu",
        use_prob_embedding=True,
        use_cost_constraint=True,
        actor_lr=3e-4,
        critic_lr=3e-4,
        constraint_method='penalty',
        penalty_weight=0.5,
        prob_emb_lr=3e-4,
    ):
        self.device = torch.device(device)
        self.gamma = gamma
        self.tau = tau
        self.act_limit = act_limit
        self.cost_limit = float(cost_limit)
        self.target_entropy = -float(act_dim)
        self.use_prob_embedding = bool(use_prob_embedding)
        self.use_cost_constraint = bool(use_cost_constraint)
        self.constraint_method = str(constraint_method)
        self.penalty_weight = float(penalty_weight)
        
        self.log_alpha = torch.tensor(np.log(alpha), dtype=torch.float32, requires_grad=True, device=self.device)
        self.update_step = 0
        self.policy_delay = 2
        self.cost_q_ema = torch.tensor(1.0, dtype=torch.float32, device=self.device)
        self.cost_limit_norm = self.cost_limit * 3.3333
        self.q_loss_history = []
        self.q_loss_warning_threshold = 10000.0

        self.prob_embedding = ProbFeatureEmbedding(in_dim=8, emb_dim=8).to(self.device) if self.use_prob_embedding else None
        
        self.actor = Actor(obs_dim, act_dim, act_limit).to(self.device)
        self.q1 = Critic(obs_dim, act_dim).to(self.device)
        self.q2 = Critic(obs_dim, act_dim).to(self.device)
        self.qc = Critic(obs_dim, act_dim).to(self.device) if self.use_cost_constraint else None
        
        self.q1_target = copy.deepcopy(self.q1).eval()
        self.q2_target = copy.deepcopy(self.q2).eval()
        self.qc_target = copy.deepcopy(self.qc).eval() if self.use_cost_constraint else None

        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=actor_lr)
        
        self.prob_emb_opt = None
        if self.use_prob_embedding:
            self.prob_emb_opt = torch.optim.Adam(self.prob_embedding.parameters(), lr=float(prob_emb_lr))
            self.prob_emb_diagnostic = ProbEmbeddingDiagnostic()
            self.prob_emb_diagnostic.capture_initial(self.prob_embedding)
        
        critic_params = list(self.q1.parameters()) + list(self.q2.parameters())
        if self.use_cost_constraint:
            critic_params += list(self.qc.parameters())
        self.critic_opt = torch.optim.Adam(critic_params, lr=critic_lr)
        
        self.alpha_opt = torch.optim.Adam([self.log_alpha], lr=8e-4)

        if self.use_cost_constraint:
            self._constraint = ConstraintHandler.create(
                method=self.constraint_method,
                penalty_weight=self.penalty_weight,
                device=str(self.device),
            )
        else:
            self._constraint = None

        self._null_multiplier = torch.tensor(0.0, device=self.device)

    @property
    def lagrangian_lambda(self):
        if self._constraint is None:
            return self._null_multiplier
        return self._constraint.get_multiplier()

    @property
    def temperature(self):
        return torch.exp(self.log_alpha).clamp(1e-5, 1.0)

    def select_action(self, obs, deterministic=False):
        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        if self.use_prob_embedding:
            obs_t = self._embed_obs(obs_t)
        action = self.actor.act(obs_t, deterministic=deterministic)
        return action.cpu().numpy()[0]

    def _embed_obs(self, obs):
        """将 20 维观察中的后 8 维概率特征通过可学习嵌入层映射"""
        base = obs[:, :12]
        prob = obs[:, 12:]
        prob_emb = self.prob_embedding(prob)
        return torch.cat([base, prob_emb], dim=-1)

    def _polyak_update(self, source_net, target_net):
        for p, p_t in zip(source_net.parameters(), target_net.parameters()):
            p_t.data.mul_(1.0 - self.tau).add_(self.tau * p.data)

    def update(self, batch):
        self.update_step += 1
        obs = torch.as_tensor(batch["obs"], dtype=torch.float32, device=self.device)
        act = torch.as_tensor(batch["act"], dtype=torch.float32, device=self.device)
        rew = torch.as_tensor(batch["rew"], dtype=torch.float32, device=self.device).unsqueeze(-1)
        cost = torch.as_tensor(batch["cost"], dtype=torch.float32, device=self.device).unsqueeze(-1)
        next_obs = torch.as_tensor(batch["next_obs"], dtype=torch.float32, device=self.device)
        done = torch.as_tensor(batch["done"], dtype=torch.float32, device=self.device).unsqueeze(-1)

        # === DEBUG: 记录奖励和成本统计 ===
        debug_info = {
            'rew_min': float(rew.min().item()),
            'rew_max': float(rew.max().item()),
            'rew_mean': float(rew.mean().item()),
            'cost_min': float(cost.min().item()),
            'cost_max': float(cost.max().item()),
            'cost_mean': float(cost.mean().item()),
        }

        if self.use_prob_embedding:
            obs_emb_for_critic = self._embed_obs(obs)
            next_obs_emb = self._embed_obs(next_obs)
        else:
            obs_emb_for_critic = obs
            next_obs_emb = next_obs

        with torch.no_grad():
            next_act, next_logp = self.actor(next_obs_emb)
            next_act_exec = _shield_action_from_obs(next_obs_emb, next_act)
            q1_t = self.q1_target(next_obs_emb, next_act_exec)
            q2_t = self.q2_target(next_obs_emb, next_act_exec)
            next_q = torch.min(q1_t, q2_t)
            
            # === DEBUG: 记录裁剪前的next_q ===
            debug_info['next_q_before_clamp_min'] = float(next_q.min().item())
            debug_info['next_q_before_clamp_max'] = float(next_q.max().item())
            debug_info['next_q_before_clamp_mean'] = float(next_q.mean().item())
            
            next_q = torch.clamp(next_q, -10.0, 10.0)  # 先裁剪next_q，防止target_q爆炸
            
            # === DEBUG: 记录裁剪后的next_q ===
            debug_info['next_q_after_clamp_min'] = float(next_q.min().item())
            debug_info['next_q_after_clamp_max'] = float(next_q.max().item())
            
            target_q = rew + self.gamma * (1.0 - done) * (next_q - self.temperature.detach() * next_logp)

            if self.use_cost_constraint:
                next_qc = self.qc_target(next_obs_emb, next_act_exec)
                debug_info['next_qc_before_clamp_min'] = float(next_qc.min().item())
                debug_info['next_qc_before_clamp_max'] = float(next_qc.max().item())
                next_qc = torch.clamp(next_qc, -10.0, 10.0)  # 先裁剪next_qc
                target_qc = cost + self.gamma * (1.0 - done) * next_qc

        # === DEBUG: 记录裁剪前的target_q ===
        debug_info['target_q_before_clamp_min'] = float(target_q.min().item())
        debug_info['target_q_before_clamp_max'] = float(target_q.max().item())
        debug_info['target_q_before_clamp_mean'] = float(target_q.mean().item())
        
        target_q = torch.clamp(target_q, -10.0, 10.0)  # 再次裁剪确保安全
        
        # === DEBUG: 记录裁剪后的target_q ===
        debug_info['target_q_after_clamp_min'] = float(target_q.min().item())
        debug_info['target_q_after_clamp_max'] = float(target_q.max().item())
        
        if self.use_cost_constraint:
            target_qc = torch.clamp(target_qc, -10.0, 10.0)
        
        # === DEBUG: 记录当前Q网络输出 ===
        q1_pred = self.q1(obs_emb_for_critic.detach(), act)
        q2_pred = self.q2(obs_emb_for_critic.detach(), act)
        debug_info['q1_pred_min'] = float(q1_pred.min().item())
        debug_info['q1_pred_max'] = float(q1_pred.max().item())
        debug_info['q1_pred_mean'] = float(q1_pred.mean().item())
        debug_info['q2_pred_min'] = float(q2_pred.min().item())
        debug_info['q2_pred_max'] = float(q2_pred.max().item())
        debug_info['q2_pred_mean'] = float(q2_pred.mean().item())
        
        q1_loss = F.mse_loss(q1_pred, target_q)
        q2_loss = F.mse_loss(q2_pred, target_q)
        qc_loss = F.mse_loss(self.qc(obs_emb_for_critic.detach(), act), target_qc) if self.use_cost_constraint else torch.tensor(0.0, device=self.device)
        self.critic_opt.zero_grad()
        total_critic_loss = q1_loss + q2_loss + qc_loss
        total_critic_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.q1.parameters(), max_norm=2.0)  # 增强梯度裁剪
        torch.nn.utils.clip_grad_norm_(self.q2.parameters(), max_norm=2.0)
        if self.use_cost_constraint:
            torch.nn.utils.clip_grad_norm_(self.qc.parameters(), max_norm=2.0)
        self.critic_opt.step()

        if self.use_prob_embedding:
            obs_emb = self._embed_obs(obs)
        else:
            obs_emb = obs

        sampled_act, logp = self.actor(obs_emb)
        sampled_exec = _shield_action_from_obs(obs_emb, sampled_act)
        # 关键修复：q_pi不detach，让梯度流向prob_embedding
        q_pi = torch.min(self.q1(obs_emb, sampled_exec), self.q2(obs_emb, sampled_exec))
        
        # === DEBUG: 记录策略Q值 ===
        debug_info['q_pi_min'] = float(q_pi.min().item())
        debug_info['q_pi_max'] = float(q_pi.max().item())
        debug_info['q_pi_mean'] = float(q_pi.mean().item())

        if self.use_cost_constraint:
            # 关键修复：qc_pi不detach，让梯度流向prob_embedding
            qc_pi = self.qc(obs_emb, sampled_exec)
            # 改进EMA：更快适应实际范围
            with torch.no_grad():
                current_magnitude = qc_pi.mean().abs().clamp(min=1e-3)
                # 使用更快的更新率，让约束更快生效
                self.cost_q_ema = 0.95 * self.cost_q_ema + 0.05 * current_magnitude
            qc_norm = qc_pi / self.cost_q_ema.detach()
            # 调整cost_limit_norm，让约束更容易触发
            cost_excess = torch.relu(qc_norm - 0.5 * self.cost_limit_norm)
        else:
            cost_excess = torch.zeros_like(q_pi)
            qc_norm = torch.zeros(1, device=self.device)

        alpha_loss = -(self.log_alpha * (logp.detach() + self.target_entropy)).mean()
        self.alpha_opt.zero_grad()
        alpha_loss.backward()
        self.alpha_opt.step()
        # 限制Alpha最小值，防止过早失去探索能力（提高下限，增强探索）
        with torch.no_grad():
            self.log_alpha.clamp_min_(np.log(0.05))

        if self._constraint is not None:
            lambda_loss = self._constraint.compute_loss(qc_norm, self.cost_limit_norm)
            if lambda_loss.requires_grad:
                self._constraint.zero_grad()
                lambda_loss.backward()
                self._constraint.step()
        else:
            lambda_loss = torch.tensor(0.0, device=self.device)

        actor_loss = torch.tensor(0.0, device=self.device)
        if self.update_step % self.policy_delay == 0:
            for p in self.q1.parameters(): p.requires_grad = False
            for p in self.q2.parameters(): p.requires_grad = False
            if self.use_cost_constraint:
                for p in self.qc.parameters(): p.requires_grad = False
            
            actor_loss = (self.temperature.detach() * logp - q_pi + self.lagrangian_lambda.detach() * cost_excess).mean()
            
            self.actor_opt.zero_grad()
            if self.prob_emb_opt is not None:
                self.prob_emb_opt.zero_grad()
            actor_loss.backward()
            
            torch.nn.utils.clip_grad_norm_(self.actor.parameters(), max_norm=2.0)  # 增强梯度裁剪
            if self.prob_emb_opt is not None:
                torch.nn.utils.clip_grad_norm_(self.prob_embedding.parameters(), max_norm=2.0)
            self.actor_opt.step()
            if self.prob_emb_opt is not None:
                self.prob_emb_opt.step()
                if hasattr(self, 'prob_emb_diagnostic') and self.prob_emb_diagnostic is not None:
                    prob_input_for_diag = obs[:, 12:]
                    self.prob_emb_diagnostic.record(self.prob_embedding, prob_input_for_diag, self.update_step)
            
            for p in self.q1.parameters(): p.requires_grad = True
            for p in self.q2.parameters(): p.requires_grad = True
            if self.use_cost_constraint:
                for p in self.qc.parameters(): p.requires_grad = True

        self._polyak_update(self.q1, self.q1_target)
        self._polyak_update(self.q2, self.q2_target)
        if self.use_cost_constraint:
            self._polyak_update(self.qc, self.qc_target)

        q_loss_total = (q1_loss + q2_loss).item()
        self.q_loss_history.append(q_loss_total)
        if len(self.q_loss_history) > 100:
            self.q_loss_history.pop(0)
        
        is_q_loss_exploding = False
        if len(self.q_loss_history) >= 10:
            recent_mean = float(np.mean(self.q_loss_history[-10:]))
            if recent_mean > self.q_loss_warning_threshold:
                is_q_loss_exploding = True
        
        # === 合并调试信息到返回结果 ===
        stats = {
            "q_loss": q_loss_total,
            "qc_loss": qc_loss.item(),
            "actor_loss": float(actor_loss.item()),
            "alpha": self.temperature.item(),
            "lambda": self.lagrangian_lambda.item() if self.use_cost_constraint else 0.0,
            "is_q_loss_exploding": is_q_loss_exploding,
        }
        # 添加调试信息
        stats.update(debug_info)
        
        return stats

    def save(self, path):
        ckpt = {
            "actor": self.actor.state_dict(),
            "q1": self.q1.state_dict(),
            "q2": self.q2.state_dict(),
            "q1_target": self.q1_target.state_dict(),
            "q2_target": self.q2_target.state_dict(),
            "log_alpha": self.log_alpha,
            "update_step": self.update_step,
            "constraint_handler": self._constraint.state_dict() if self._constraint is not None else {},
        }
        if self.use_cost_constraint:
            ckpt["qc"] = self.qc.state_dict()
            ckpt["qc_target"] = self.qc_target.state_dict()
        if self.use_prob_embedding:
            ckpt["prob_embedding"] = self.prob_embedding.state_dict()
        torch.save(ckpt, path)

    def load(self, path):
        ckpt = torch.load(path, map_location=self.device, weights_only=False)
        self.actor.load_state_dict(ckpt["actor"])
        self.q1.load_state_dict(ckpt["q1"])
        self.q2.load_state_dict(ckpt["q2"])
        if "q1_target" in ckpt:
            self.q1_target.load_state_dict(ckpt["q1_target"])
            self.q2_target.load_state_dict(ckpt["q2_target"])
        else:
            self.q1_target = copy.deepcopy(self.q1)
            self.q2_target = copy.deepcopy(self.q2)
        if self.use_cost_constraint and "qc" in ckpt:
            self.qc.load_state_dict(ckpt["qc"])
            if "qc_target" in ckpt:
                self.qc_target.load_state_dict(ckpt["qc_target"])
            else:
                self.qc_target = copy.deepcopy(self.qc)
            if self._constraint is not None and "constraint_handler" in ckpt:
                self._constraint.load_state_dict(ckpt["constraint_handler"])
        if self.use_prob_embedding and "prob_embedding" in ckpt:
            self.prob_embedding.load_state_dict(ckpt["prob_embedding"])
        self.log_alpha.data = ckpt["log_alpha"].to(self.device)
        if "update_step" in ckpt:
            self.update_step = int(ckpt["update_step"])


class DeterministicActor(nn.Module):
    def __init__(self, obs_dim, act_dim, act_limit):
        super().__init__()
        self.net = build_mlp([obs_dim, 256, 256, 256, act_dim], act=nn.ReLU, out_act=nn.Identity)
        last = self.net[-2] if len(self.net) >= 2 else None
        if isinstance(last, nn.Linear):
            nn.init.uniform_(last.weight, -3e-3, 3e-3)
            nn.init.constant_(last.bias, 0.0)
        self.act_limit = float(act_limit)

    def forward(self, obs):
        return self.act_limit * torch.tanh(self.net(obs))


class ValueNet(nn.Module):
    def __init__(self, obs_dim):
        super().__init__()
        self.v = build_mlp([obs_dim, 256, 256, 1], act=nn.ReLU, out_act=nn.Identity)

    def forward(self, obs):
        return self.v(obs)


def _to_tensors(batch, device):
    obs = torch.as_tensor(batch["obs"], dtype=torch.float32, device=device)
    act = torch.as_tensor(batch["act"], dtype=torch.float32, device=device)
    rew = torch.as_tensor(batch["rew"], dtype=torch.float32, device=device).unsqueeze(-1)
    next_obs = torch.as_tensor(batch["next_obs"], dtype=torch.float32, device=device)
    done = torch.as_tensor(batch["done"], dtype=torch.float32, device=device).unsqueeze(-1)
    return obs, act, rew, next_obs, done


class SAC:
    def __init__(
        self,
        obs_dim,
        act_dim=1,
        act_limit=2.0,
        gamma=0.99,
        tau=0.005,
        alpha=0.2,
        device="cpu",
        auto_alpha=True,
    ):
        self.device = torch.device(device)
        self.gamma = float(gamma)
        self.tau = float(tau)
        self.act_limit = float(act_limit)
        self.target_entropy = -float(act_dim)
        self.auto_alpha = bool(auto_alpha)

        self.actor = Actor(obs_dim, act_dim, act_limit).to(self.device)
        self.q1 = Critic(obs_dim, act_dim).to(self.device)
        self.q2 = Critic(obs_dim, act_dim).to(self.device)
        self.q1_target = copy.deepcopy(self.q1).eval()
        self.q2_target = copy.deepcopy(self.q2).eval()

        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=3e-4)
        self.critic_opt = torch.optim.Adam(list(self.q1.parameters()) + list(self.q2.parameters()), lr=3e-4)

        self.log_alpha = torch.tensor(np.log(alpha), dtype=torch.float32, requires_grad=True, device=self.device)
        self.alpha_opt = torch.optim.Adam([self.log_alpha], lr=1e-3)

    @property
    def temperature(self):
        return torch.exp(self.log_alpha).clamp(1e-5, 1.0)

    def select_action(self, obs, deterministic=False):
        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        action = self.actor.act(obs_t, deterministic=deterministic)
        return action.cpu().numpy()[0]

    def _polyak_update(self, source_net, target_net):
        for p, p_t in zip(source_net.parameters(), target_net.parameters()):
            p_t.data.mul_(1.0 - self.tau).add_(self.tau * p.data)

    def update(self, batch):
        obs, act, rew, next_obs, done = _to_tensors(batch, self.device)

        with torch.no_grad():
            next_act, next_logp = self.actor(next_obs)
            next_exec = _shield_action_from_obs(next_obs, next_act)
            q1_t = self.q1_target(next_obs, next_exec)
            q2_t = self.q2_target(next_obs, next_exec)
            next_q = torch.min(q1_t, q2_t)
            target_q = rew + self.gamma * (1.0 - done) * (next_q - self.temperature.detach() * next_logp)

        q1_loss = F.mse_loss(self.q1(obs, act), target_q)
        q2_loss = F.mse_loss(self.q2(obs, act), target_q)

        self.critic_opt.zero_grad()
        (q1_loss + q2_loss).backward()
        torch.nn.utils.clip_grad_norm_(self.q1.parameters(), max_norm=10.0)
        torch.nn.utils.clip_grad_norm_(self.q2.parameters(), max_norm=10.0)
        self.critic_opt.step()

        for p in self.q1.parameters():
            p.requires_grad = False
        for p in self.q2.parameters():
            p.requires_grad = False

        sampled_act, logp = self.actor(obs)
        sampled_exec = _shield_action_from_obs(obs, sampled_act)
        q_pi = torch.min(self.q1(obs, sampled_exec), self.q2(obs, sampled_exec))
        actor_loss = (self.temperature.detach() * logp - q_pi).mean()

        self.actor_opt.zero_grad()
        actor_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.actor.parameters(), max_norm=10.0)
        self.actor_opt.step()

        for p in self.q1.parameters():
            p.requires_grad = True
        for p in self.q2.parameters():
            p.requires_grad = True

        alpha_loss = torch.tensor(0.0, device=self.device)
        if self.auto_alpha:
            alpha_loss = -(self.log_alpha * (logp.detach() + self.target_entropy)).mean()
            self.alpha_opt.zero_grad()
            alpha_loss.backward()
            self.alpha_opt.step()

        self._polyak_update(self.q1, self.q1_target)
        self._polyak_update(self.q2, self.q2_target)

        return {
            "q_loss": (q1_loss + q2_loss).item(),
            "actor_loss": actor_loss.item(),
            "alpha": self.temperature.item(),
            "alpha_loss": alpha_loss.item() if isinstance(alpha_loss, torch.Tensor) else float(alpha_loss),
        }

    def save(self, path):
        torch.save(
            {
                "actor": self.actor.state_dict(),
                "q1": self.q1.state_dict(),
                "q2": self.q2.state_dict(),
                "log_alpha": self.log_alpha,
            },
            path,
        )

    def load(self, path):
        ckpt = torch.load(path, map_location=self.device, weights_only=False)
        self.actor.load_state_dict(ckpt["actor"])
        self.q1.load_state_dict(ckpt["q1"])
        self.q2.load_state_dict(ckpt["q2"])
        self.log_alpha.data = ckpt["log_alpha"].to(self.device)
        self.q1_target = copy.deepcopy(self.q1).eval()
        self.q2_target = copy.deepcopy(self.q2).eval()


class DDPG:
    def __init__(self, obs_dim, act_dim=1, act_limit=2.0, gamma=0.99, tau=0.005, device="cpu"):
        self.device = torch.device(device)
        self.gamma = float(gamma)
        self.tau = float(tau)
        self.act_limit = float(act_limit)

        self.actor = DeterministicActor(obs_dim, act_dim, act_limit).to(self.device)
        self.q = Critic(obs_dim, act_dim).to(self.device)
        self.actor_target = copy.deepcopy(self.actor).eval()
        self.q_target = copy.deepcopy(self.q).eval()

        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=1e-4)
        self.critic_opt = torch.optim.Adam(self.q.parameters(), lr=1e-3)

    def select_action(self, obs, deterministic=True):
        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        with torch.no_grad():
            a = self.actor(obs_t)
        return a.cpu().numpy()[0]

    def _polyak_update(self, source_net, target_net):
        for p, p_t in zip(source_net.parameters(), target_net.parameters()):
            p_t.data.mul_(1.0 - self.tau).add_(self.tau * p.data)

    def update(self, batch):
        obs, act, rew, next_obs, done = _to_tensors(batch, self.device)

        with torch.no_grad():
            next_act = self.actor_target(next_obs)
            next_act = _shield_action_from_obs(next_obs, next_act)
            target_q = rew + self.gamma * (1.0 - done) * self.q_target(next_obs, next_act)

        q_loss = F.mse_loss(self.q(obs, act), target_q)
        self.critic_opt.zero_grad()
        q_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.q.parameters(), max_norm=10.0)
        self.critic_opt.step()

        for p in self.q.parameters():
            p.requires_grad = False
        a_pi = self.actor(obs)
        a_exec = _shield_action_from_obs(obs, a_pi)
        actor_loss = -(self.q(obs, a_exec)).mean() + 2e-2 * (a_pi ** 2).mean()
        self.actor_opt.zero_grad()
        actor_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.actor.parameters(), max_norm=10.0)
        self.actor_opt.step()
        for p in self.q.parameters():
            p.requires_grad = True

        self._polyak_update(self.actor, self.actor_target)
        self._polyak_update(self.q, self.q_target)

        return {"q_loss": q_loss.item(), "actor_loss": actor_loss.item()}

    def save(self, path):
        torch.save(
            {
                "actor": self.actor.state_dict(),
                "q": self.q.state_dict(),
            },
            path,
        )

    def load(self, path):
        ckpt = torch.load(path, map_location=self.device, weights_only=False)
        self.actor.load_state_dict(ckpt["actor"])
        self.q.load_state_dict(ckpt["q"])
        self.actor_target = copy.deepcopy(self.actor).eval()
        self.q_target = copy.deepcopy(self.q).eval()


class TD3:
    def __init__(
        self,
        obs_dim,
        act_dim=1,
        act_limit=2.0,
        gamma=0.99,
        tau=0.005,
        policy_noise=0.2,
        noise_clip=0.5,
        policy_delay=2,
        device="cpu",
    ):
        self.device = torch.device(device)
        self.gamma = float(gamma)
        self.tau = float(tau)
        self.act_limit = float(act_limit)
        self.policy_noise = float(policy_noise)
        self.noise_clip = float(noise_clip)
        self.policy_delay = int(policy_delay)
        self.update_it = 0

        self.actor = DeterministicActor(obs_dim, act_dim, act_limit).to(self.device)
        self.q1 = Critic(obs_dim, act_dim).to(self.device)
        self.q2 = Critic(obs_dim, act_dim).to(self.device)
        self.actor_target = copy.deepcopy(self.actor).eval()
        self.q1_target = copy.deepcopy(self.q1).eval()
        self.q2_target = copy.deepcopy(self.q2).eval()

        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=1e-4)
        self.critic_opt = torch.optim.Adam(list(self.q1.parameters()) + list(self.q2.parameters()), lr=1e-3)

    def select_action(self, obs, deterministic=True):
        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        with torch.no_grad():
            a = self.actor(obs_t)
        return a.cpu().numpy()[0]

    def _polyak_update(self, source_net, target_net):
        for p, p_t in zip(source_net.parameters(), target_net.parameters()):
            p_t.data.mul_(1.0 - self.tau).add_(self.tau * p.data)

    def update(self, batch):
        self.update_it += 1
        obs, act, rew, next_obs, done = _to_tensors(batch, self.device)

        with torch.no_grad():
            noise = (torch.randn_like(act) * self.policy_noise).clamp(-self.noise_clip, self.noise_clip)
            next_act = (self.actor_target(next_obs) + noise).clamp(-self.act_limit, self.act_limit)
            next_act = _shield_action_from_obs(next_obs, next_act)
            target_q = rew + self.gamma * (1.0 - done) * torch.min(
                self.q1_target(next_obs, next_act), self.q2_target(next_obs, next_act)
            )

        q1_loss = F.mse_loss(self.q1(obs, act), target_q)
        q2_loss = F.mse_loss(self.q2(obs, act), target_q)
        self.critic_opt.zero_grad()
        (q1_loss + q2_loss).backward()
        torch.nn.utils.clip_grad_norm_(self.q1.parameters(), max_norm=10.0)
        torch.nn.utils.clip_grad_norm_(self.q2.parameters(), max_norm=10.0)
        self.critic_opt.step()

        actor_loss = torch.tensor(0.0, device=self.device)
        if self.update_it % self.policy_delay == 0:
            for p in self.q1.parameters():
                p.requires_grad = False
            a_pi = self.actor(obs)
            a_exec = _shield_action_from_obs(obs, a_pi)
            actor_loss = -(self.q1(obs, a_exec)).mean() + 5e-3 * (a_pi ** 2).mean()
            self.actor_opt.zero_grad()
            actor_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.actor.parameters(), max_norm=10.0)
            self.actor_opt.step()
            for p in self.q1.parameters():
                p.requires_grad = True

            self._polyak_update(self.actor, self.actor_target)
            self._polyak_update(self.q1, self.q1_target)
            self._polyak_update(self.q2, self.q2_target)
        else:
            self._polyak_update(self.q1, self.q1_target)
            self._polyak_update(self.q2, self.q2_target)

        return {
            "q_loss": (q1_loss + q2_loss).item(),
            "actor_loss": actor_loss.item() if isinstance(actor_loss, torch.Tensor) else float(actor_loss),
        }

    def save(self, path):
        torch.save(
            {
                "actor": self.actor.state_dict(),
                "q1": self.q1.state_dict(),
                "q2": self.q2.state_dict(),
            },
            path,
        )

    def load(self, path):
        ckpt = torch.load(path, map_location=self.device, weights_only=False)
        self.actor.load_state_dict(ckpt["actor"])
        self.q1.load_state_dict(ckpt["q1"])
        self.q2.load_state_dict(ckpt["q2"])
        self.actor_target = copy.deepcopy(self.actor).eval()
        self.q1_target = copy.deepcopy(self.q1).eval()
        self.q2_target = copy.deepcopy(self.q2).eval()


class PPOActor(nn.Module):
    def __init__(self, obs_dim, act_dim, act_limit):
        super().__init__()
        self.net = build_mlp([obs_dim, 256, 256, act_dim], act=nn.Tanh, out_act=nn.Identity)
        self.log_std = nn.Parameter(torch.zeros(act_dim))
        self.act_limit = float(act_limit)

    def forward(self, obs):
        mu = self.net(obs)
        std = torch.exp(self.log_std).clamp(1e-4, 10.0)
        return mu, std

    def sample(self, obs):
        mu, std = self.forward(obs)
        dist = Normal(mu, std)
        pre_tanh = dist.rsample()
        logp = dist.log_prob(pre_tanh).sum(dim=-1, keepdim=True)
        logp -= (2 * (np.log(2) - pre_tanh - F.softplus(-2 * pre_tanh))).sum(dim=-1, keepdim=True)
        a = torch.tanh(pre_tanh) * self.act_limit
        return a, logp

    def act(self, obs, deterministic=False):
        mu, std = self.forward(obs)
        if deterministic:
            a = mu
        else:
            a = Normal(mu, std).sample()
        a = torch.tanh(a) * self.act_limit
        a = _shield_action_from_obs(obs, a)
        return a


class PPO:
    def __init__(
        self,
        obs_dim,
        act_dim=1,
        act_limit=2.0,
        gamma=0.99,
        lam=0.95,
        clip_ratio=0.2,
        pi_lr=3e-4,
        vf_lr=1e-3,
        train_iters=80,
        target_kl=0.02,
        device="cpu",
    ):
        self.device = torch.device(device)
        self.gamma = float(gamma)
        self.lam = float(lam)
        self.clip_ratio = float(clip_ratio)
        self.train_iters = int(train_iters)
        self.target_kl = float(target_kl)
        self.act_limit = float(act_limit)

        self.pi = PPOActor(obs_dim, act_dim, act_limit).to(self.device)
        self.v = ValueNet(obs_dim).to(self.device)
        self.pi_opt = torch.optim.Adam(self.pi.parameters(), lr=pi_lr)
        self.v_opt = torch.optim.Adam(self.v.parameters(), lr=vf_lr)

    def select_action(self, obs, deterministic=False):
        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        with torch.no_grad():
            a = self.pi.act(obs_t, deterministic=deterministic)
        return a.cpu().numpy()[0]

    def compute_gae(self, rewards, values, dones, last_value):
        """
        学术道德修正：正确处理 episode 边界。
        当 done=True 时，gae 应重置为 0，避免跨 episode 的 bootstrap 错误。
        """
        adv = np.zeros_like(rewards, dtype=np.float32)
        gae = 0.0
        for t in reversed(range(len(rewards))):
            if dones[t] > 0.5:
                gae = 0.0
            next_v = 0.0 if dones[t] > 0.5 else (last_value if t == len(rewards) - 1 else values[t + 1])
            delta = rewards[t] + self.gamma * next_v - values[t]
            gae = delta + self.gamma * self.lam * gae
            adv[t] = gae
        ret = adv + values
        return adv, ret

    def update(self, data):
        obs = torch.as_tensor(data["obs"], dtype=torch.float32, device=self.device)
        act = torch.as_tensor(data["act"], dtype=torch.float32, device=self.device)
        adv = torch.as_tensor(data["adv"], dtype=torch.float32, device=self.device).unsqueeze(-1)
        ret = torch.as_tensor(data["ret"], dtype=torch.float32, device=self.device).unsqueeze(-1)
        logp_old = torch.as_tensor(data["logp"], dtype=torch.float32, device=self.device).unsqueeze(-1)

        adv = (adv - adv.mean()) / (adv.std() + 1e-8)

        pi_loss_v = 0.0
        v_loss_v = 0.0
        kl_v = 0.0

        for _ in range(self.train_iters):
            mu, std = self.pi(obs)
            dist = Normal(mu, std)
            pre_tanh = torch.atanh((act / self.act_limit).clamp(-0.999, 0.999))
            logp = dist.log_prob(pre_tanh).sum(dim=-1, keepdim=True)
            logp -= (2 * (np.log(2) - pre_tanh - F.softplus(-2 * pre_tanh))).sum(dim=-1, keepdim=True)
            ratio = torch.exp(logp - logp_old)
            clip_adv = torch.clamp(ratio, 1 - self.clip_ratio, 1 + self.clip_ratio) * adv
            pi_loss = -(torch.min(ratio * adv, clip_adv)).mean()

            v_pred = self.v(obs)
            v_loss = F.mse_loss(v_pred, ret)

            self.pi_opt.zero_grad()
            pi_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.pi.parameters(), max_norm=10.0)
            self.pi_opt.step()

            self.v_opt.zero_grad()
            v_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.v.parameters(), max_norm=10.0)
            self.v_opt.step()

            with torch.no_grad():
                kl = (logp_old - logp).mean().item()
            pi_loss_v = float(pi_loss.item())
            v_loss_v = float(v_loss.item())
            kl_v = float(kl)
            if kl > 1.5 * self.target_kl:
                break

        return {"pi_loss": pi_loss_v, "v_loss": v_loss_v, "kl": kl_v}

    def save(self, path):
        torch.save({"pi": self.pi.state_dict(), "v": self.v.state_dict()}, path)

    def load(self, path):
        ckpt = torch.load(path, map_location=self.device, weights_only=False)
        self.pi.load_state_dict(ckpt["pi"])
        self.v.load_state_dict(ckpt["v"])
