"""Mô-đun thử nghiệm PPO thích nghi (phần của Chi).

Giữ nguyên ``mario_ppo/ppo.py`` và ``mario_ppo/train.py``. Các hàm ở đây tái dùng
các khối của PPO gốc để bảo đảm khi hệ số entropy hằng bằng ``cfg.ent_coef`` và
``aux_coef = 0`` thì mất mát, gradient và vòng cập nhật khớp bản gốc trên cùng batch.

Các phần đã có giao diện độc lập, có thể kiểm bằng dữ liệu giả có đánh dấu:
  - ``beta_from_u``: β(s) = 0,003 + 0,027 × u(s), u(s) ∈ [0, 1], ngắt gradient.
  - ``adaptive_ppo_loss``: thay entropy hằng bằng −mean[β(s) × H(π|s)].
  - ``branch_aux_loss``: cross-entropy có trọng số từ phân phối q của các nhánh.
  - ``adaptive_ppo_update``: vòng cập nhật nhiều epoch, nhận predictor u(s) đóng băng
    và/hoặc batch phụ; khi tắt hết cải tiến thì tương đương ``ppo_update``.
  - ``meta_beta_gradient``: một bước cập nhật PPO khả vi để lấy gradient ngoài theo β
    trên batch nhỏ (dùng cho kiểm tra sai phân hữu hạn).
"""
from __future__ import annotations

import torch
from torch.distributions import Categorical

from mario_ppo.ppo import approx_kl_and_clipfrac, clipped_policy_loss, value_loss

DEFAULT_BETA_MIN = 0.003
DEFAULT_BETA_MAX = 0.03


def _as_1d_float(value, name):
    if not torch.is_tensor(value):
        value = torch.as_tensor(value, dtype=torch.float32)
    else:
        value = value.detach().to(dtype=torch.float32)
    if value.ndim == 2 and value.shape[1] == 1:
        value = value[:, 0]
    if value.ndim != 1:
        raise ValueError(f"{name} phải có shape (B,) hoặc (B, 1), nhận {tuple(value.shape)}")
    if not torch.isfinite(value).all():
        raise ValueError(f"{name} có giá trị không hữu hạn")
    return value


def beta_from_u(u, beta_min=DEFAULT_BETA_MIN, beta_max=DEFAULT_BETA_MAX):
    """Tính β(s) = beta_min + (beta_max - beta_min) × u(s).

    ``u(s)`` là điểm trong [0, 1] từ mô hình dự đoán đã đóng băng. Gradient bị ngắt
    hoàn toàn qua predictor. Biên [0, 1] được kiểm tra; sai lệch số rất nhỏ quanh
    biên được kẹp lại.
    """
    if not (torch.isfinite(torch.tensor(float(beta_min))) and torch.isfinite(torch.tensor(float(beta_max)))):
        raise ValueError("beta_min/beta_max phải hữu hạn")
    if beta_min < 0 or beta_max < beta_min:
        raise ValueError("cần 0 <= beta_min <= beta_max")
    u = _as_1d_float(u, "u")
    tol = 1e-6
    if (u < -tol).any() or (u > 1.0 + tol).any():
        raise ValueError("u(s) phải nằm trong [0, 1]")
    u = u.clamp(0.0, 1.0).detach()
    return beta_min + (beta_max - beta_min) * u


def _check_beta(beta, shape, device, dtype):
    if not torch.is_tensor(beta):
        beta = torch.as_tensor(beta, dtype=dtype, device=device)
    else:
        beta = beta.to(device=device, dtype=dtype)
    if beta.shape != shape:
        raise ValueError(f"beta_per_sample phải có shape {tuple(shape)}, nhận {tuple(beta.shape)}")
    if not torch.isfinite(beta).all():
        raise ValueError("beta_per_sample có giá trị không hữu hạn")
    if (beta < 0).any():
        raise ValueError("beta_per_sample phải không âm")
    return beta


def branch_aux_loss(logits, target_probs, weights=None):
    """Cross-entropy có trọng số giữa logits của actor và phân phối mục tiêu q.

    ``target_probs`` có shape (B, A), mỗi hàng là một phân phối xác suất trên các
    hành động (q của bảy nhánh). ``weights`` (tùy chọn) shape (B,) dùng để giảm
    trọng số trạng thái ít mẫu hoặc độ bất định cao.
    """
    if logits.ndim != 2:
        raise ValueError("logits phải có shape (B, A)")
    if not torch.isfinite(logits).all():
        raise ValueError("logits phải hữu hạn")
    target = torch.as_tensor(target_probs, dtype=logits.dtype, device=logits.device).detach()
    if target.shape != logits.shape:
        raise ValueError(f"target_probs phải có shape {tuple(logits.shape)}, nhận {tuple(target.shape)}")
    if not torch.isfinite(target).all() or (target < 0).any():
        raise ValueError("target_probs phải hữu hạn và không âm")
    row_sum = target.sum(dim=-1)
    if not torch.allclose(row_sum, torch.ones_like(row_sum), atol=1e-5, rtol=0):
        raise ValueError("mỗi hàng target_probs phải cộng bằng 1")
    log_probs = torch.log_softmax(logits, dim=-1)
    ce = -(target * log_probs).sum(dim=-1)
    if weights is None:
        return ce.mean()
    weights = _as_1d_float(weights, "weights").to(device=logits.device, dtype=logits.dtype)
    if weights.shape != ce.shape:
        raise ValueError(f"weights phải có shape {tuple(ce.shape)}, nhận {tuple(weights.shape)}")
    if (weights < 0).any():
        raise ValueError("weights phải không âm")
    total = weights.sum()
    if total <= 0:
        raise ValueError("tổng weights phải dương")
    return (weights * ce).sum() / total


def adaptive_ppo_loss(new_logp, entropy, values, batch, cfg, beta_per_sample=None):
    """Mất mát tổng PPO với tùy chọn hệ số entropy phụ thuộc trạng thái β(s).

    Khi ``beta_per_sample is None``: dùng ``cfg.ent_coef`` hằng, giống ``ppo_loss``.
    Khi có ``beta_per_sample`` shape (B,): thay
    ``cfg.ent_coef * mean(entropy)`` bằng ``mean(beta_per_sample * entropy)``.
    Không nhân hai số trung bình tách rời.
    """
    log_ratio = new_logp - batch["old_logp"]
    ratio = log_ratio.exp()

    adv = batch["advantages"]
    if cfg.norm_adv:  # chỉ chuẩn hóa lợi thế đưa vào actor; returns giữ nguyên
        adv = (adv - adv.mean()) / (adv.std(unbiased=False) + 1e-8)

    pg_loss = clipped_policy_loss(ratio, adv, cfg.clip_coef)
    if cfg.clip_vloss:
        v_loss = value_loss(values, batch["returns"], old_values=batch["old_values"], clip=cfg.clip_coef)
    else:
        v_loss = value_loss(values, batch["returns"])

    ent = entropy.mean()
    if beta_per_sample is None:
        ent_term = cfg.ent_coef * ent
        beta_mean = None
    else:
        beta = _check_beta(beta_per_sample, entropy.shape, entropy.device, entropy.dtype)
        ent_term = (beta * entropy).mean()
        beta_mean = float(beta.mean().item())
    loss = pg_loss + cfg.vf_coef * v_loss - ent_term

    with torch.no_grad():
        approx_kl, clipfrac = approx_kl_and_clipfrac(log_ratio.detach(), cfg.clip_coef)
    stats = {"policy_loss": pg_loss.item(), "value_loss": v_loss.item(), "entropy": ent.item(),
             "approx_kl": float(approx_kl), "clipfrac": float(clipfrac)}
    if beta_mean is not None:
        stats["beta_mean"] = beta_mean
    return loss, stats


def _validate_aux_batch(aux_batch, device, dtype=None):
    if "target_probs" not in aux_batch:
        raise ValueError("aux_batch cần có 'target_probs'")
    if "obs" in aux_batch and "features" in aux_batch:
        raise ValueError("aux_batch chỉ được có một trong 'obs' hoặc 'features'")
    if "obs" in aux_batch:
        obs = aux_batch["obs"].to(device)
        target = aux_batch["target_probs"].to(device)
        weights = aux_batch.get("weights")
        if weights is not None:
            weights = weights.to(device)
        return obs, target, weights, "obs"
    if "features" in aux_batch:
        features = aux_batch["features"].detach().to(device=device)
        if dtype is not None:
            features = features.to(dtype=dtype)
        target = aux_batch["target_probs"].to(device)
        weights = aux_batch.get("weights")
        if weights is not None:
            weights = weights.to(device)
        return features, target, weights, "features"
    raise ValueError("aux_batch cần có 'obs' hoặc 'features' và 'target_probs'")


def adaptive_ppo_update(model, optimizer, batch, cfg, *, beta_fn=None, u_predictor=None,
                        beta_min=DEFAULT_BETA_MIN, beta_max=DEFAULT_BETA_MAX, aux_batch=None,
                        aux_coef=None, aux_batch_size=None, aux_seed=None):
    """Một lần cập nhật PPO có thể bật β(s) và/hoặc loss phụ từ các nhánh.

    - ``u_predictor``: callable nhận obs của minibatch, trả u(s) ∈ [0, 1]. Được gọi
      trong ``torch.no_grad()`` để ngắt gradient; β(s) tính lại trên đúng minibatch
      sau khi xáo thứ tự.
    - ``beta_fn``: callable nhận obs, trả thẳng β(s) (đã ngắt gradient). Dùng cho
      các đối chứng β hằng / β bị xáo; nếu có ``u_predictor`` thì không truyền ``beta_fn``.
      Riêng hàm do ``shuffled_beta_fn`` tạo được đánh dấu scope rollout: tính một
      hoán vị trên toàn rollout rồi giữ β đi cùng mẫu qua mọi minibatch và epoch.
    - ``aux_batch``: dict có ``target_probs`` và một trong hai khóa:

      * ``obs``: ảnh uint8 (M, C, 84, 84) đưa qua toàn bộ ``model``;
      * ``features``: đặc trưng 512 chiều của bộ mã hóa chung đã đóng băng, đưa qua
        riêng ``model.policy`` (không lan gradient vào encoder).

      Chỉ dùng khi ``aux_coef`` khác 0; batch PPO chuẩn không bị trộn dữ liệu ép nút.
      ``aux_coef``, ``aux_batch_size``, ``aux_seed`` có thể truyền riêng; nếu bỏ qua
      thì đọc từ ``cfg`` như trước.

    Khi ``beta_fn=None``, ``u_predictor=None`` và ``aux_coef=0``: cùng thứ tự RNG,
    cùng phép tính với ``ppo_update`` gốc.
    """
    if beta_fn is not None and u_predictor is not None:
        raise ValueError("chỉ truyền một trong beta_fn hoặc u_predictor")
    if aux_coef is None:
        coef = float(getattr(cfg, "aux_coef", 0.0) or 0.0)
    else:
        coef = float(aux_coef)
    if not torch.isfinite(torch.tensor(coef)) or coef < 0:
        raise ValueError("aux_coef phải hữu hạn và không âm")
    use_aux = aux_batch is not None and coef != 0.0

    B = batch["obs"].shape[0]
    device = batch["obs"].device
    params = list(model.parameters())
    model_dtype = params[0].dtype if params else torch.float32
    sums, n_updates = {}, 0
    aux_sum = 0.0
    rollout_beta = None
    if beta_fn is not None and getattr(beta_fn, "scope", None) == "rollout":
        with torch.no_grad():
            rollout_beta = beta_fn(batch["obs"])
        if not torch.is_tensor(rollout_beta):
            rollout_beta = torch.as_tensor(rollout_beta, dtype=model_dtype, device=device)
        rollout_beta = rollout_beta.detach().to(device=device, dtype=model_dtype)
        if rollout_beta.shape != (B,):
            raise ValueError(f"rollout beta phải có shape ({B},), nhận {tuple(rollout_beta.shape)}")
        if not torch.isfinite(rollout_beta).all() or (rollout_beta < 0).any():
            raise ValueError("rollout beta phải hữu hạn và không âm")
    aux_input = aux_target = aux_weights = None
    aux_kind = None
    aux_gen = None
    aux_size = 0
    if use_aux:
        aux_input, aux_target, aux_weights, aux_kind = _validate_aux_batch(aux_batch, device, model_dtype)
        if aux_kind == "features" and not hasattr(model, "policy"):
            raise ValueError("aux_batch dạng features cần model có thuộc tính policy")
        M = aux_input.shape[0]
        if M == 0:
            raise ValueError("aux_batch rỗng")
        if aux_batch_size is None:
            aux_size = int(getattr(cfg, "aux_batch_size", 0) or max(1, B // cfg.num_minibatches))
        else:
            aux_size = int(aux_batch_size)
        if aux_size < 1:
            aux_size = max(1, B // cfg.num_minibatches)
        aux_size = min(aux_size, M)
        seed = int(getattr(cfg, "aux_seed", 0)) if aux_seed is None else int(aux_seed)
        aux_gen = torch.Generator(device="cpu").manual_seed(seed)

    for _ in range(cfg.update_epochs):
        perm = torch.randperm(B, device=device)
        epoch_kl = []
        for idx in torch.tensor_split(perm, cfg.num_minibatches):
            mb = {k: v[idx] for k, v in batch.items()}
            logits, values = model(mb["obs"])
            dist = Categorical(logits=logits)
            new_logp = dist.log_prob(mb["actions"])
            entropy = dist.entropy()

            beta = None
            if u_predictor is not None:
                with torch.no_grad():
                    u = u_predictor(mb["obs"])
                beta = beta_from_u(u, beta_min, beta_max)
                beta = beta.to(device=entropy.device, dtype=entropy.dtype)
            elif rollout_beta is not None:
                beta = rollout_beta[idx].to(device=entropy.device, dtype=entropy.dtype)
            elif beta_fn is not None:
                with torch.no_grad():
                    beta = beta_fn(mb["obs"])
                if not torch.is_tensor(beta):
                    beta = torch.as_tensor(beta, dtype=entropy.dtype, device=entropy.device)
                beta = beta.detach().to(device=entropy.device, dtype=entropy.dtype)

            loss, stats = adaptive_ppo_loss(new_logp, entropy, values, mb, cfg, beta_per_sample=beta)
            if use_aux:
                aux_idx = torch.randperm(aux_input.shape[0], generator=aux_gen)[:aux_size].to(device)
                if aux_kind == "obs":
                    aux_logits, _ = model(aux_input[aux_idx])
                else:
                    aux_logits = model.policy(aux_input[aux_idx])
                w = aux_weights[aux_idx] if aux_weights is not None else None
                aux_loss = branch_aux_loss(aux_logits, aux_target[aux_idx], w)
                loss = loss + coef * aux_loss
                aux_sum += float(aux_loss.item())

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
            optimizer.step()

            for k, v in stats.items():
                sums[k] = sums.get(k, 0.0) + v
            epoch_kl.append(stats["approx_kl"])
            n_updates += 1

        if cfg.target_kl is not None and sum(epoch_kl) / len(epoch_kl) > cfg.target_kl:
            break

    out = {k: v / n_updates for k, v in sums.items()}
    if use_aux:
        out["aux_loss"] = aux_sum / n_updates
    out["minibatch_updates"] = n_updates
    return out


def feature_u_predictor(encoder, predictor, mean=None, std=None):
    """Bọc predictor trên đặc trưng 512 chiều thành ``u_predictor`` nhận ảnh thô.

    ``encoder`` là bộ mã hóa đóng băng dùng chung (ví dụ ``model.encoder`` của
    checkpoint 1-4) và ``predictor`` nhận batch đặc trưng đã chuẩn hóa. ``mean`` và
    ``std`` là thống kê chuẩn hóa trên tập train (tùy chọn, cùng shape với đặc
    trưng); nếu có thì đặc trưng được tính ``(x - mean) / std`` trước khi đưa vào
    predictor. Hàm trả về callable nhận ``obs`` uint8 (B, C, 84, 84) và trả ``u(s)``;
    toàn bộ phép tính chạy trong ``torch.no_grad()``.
    """
    def _stat(value, name):
        if value is None:
            return None
        tensor = torch.as_tensor(value, dtype=torch.float32).detach().clone()
        if tensor.ndim != 1 or not torch.isfinite(tensor).all():
            raise ValueError(f"{name} phải là vector hữu hạn một chiều")
        return tensor

    mean_t, std_t = _stat(mean, "mean"), _stat(std, "std")
    if (mean_t is None) != (std_t is None):
        raise ValueError("cần truyền cả mean và std hoặc bỏ cả hai")
    if mean_t is not None and mean_t.shape != std_t.shape:
        raise ValueError("mean và std phải cùng shape")
    if std_t is not None and (std_t <= 0).any():
        raise ValueError("std phải dương")

    def predict(obs):
        with torch.no_grad():
            if not torch.is_tensor(obs):
                obs = torch.as_tensor(obs)
            features = encoder(obs.float() / 255.0)
            if mean_t is not None:
                if features.shape[-1] != mean_t.shape[0] or std_t.shape[0] != mean_t.shape[0]:
                    raise ValueError("mean/std không khớp số chiều đặc trưng")
                mean_d = mean_t.to(device=features.device, dtype=features.dtype)
                std_d = std_t.to(device=features.device, dtype=features.dtype)
                features = (features - mean_d) / std_d
            return predictor(features)

    return predict


def constant_beta_fn(value, *, batch_size=None):
    """Trả ``beta_fn`` hằng cho các đối chứng β cố định (hoặc β trung bình)."""
    value = float(value)
    if not torch.isfinite(torch.tensor(value)) or value < 0:
        raise ValueError("beta phải hữu hạn và không âm")

    def beta_fn(obs):
        n = obs.shape[0] if batch_size is None else int(batch_size)
        return torch.full((n,), value, dtype=torch.float32)

    return beta_fn


def shuffled_beta_fn(u_predictor, *, beta_min=DEFAULT_BETA_MIN, beta_max=DEFAULT_BETA_MAX,
                     seed=0, predictor_batch_size=128):
    """Trả beta_fn xáo một lần trên toàn rollout, không gắn β với trạng thái gốc.

    Giữ nguyên đa tập hợp β của rollout; sau hoán vị, β được gắn với vị trí mẫu
    mới và adaptive_ppo_update giữ nó cố định qua mọi minibatch/epoch. Predictor
    được gọi theo khối để giới hạn bộ nhớ ảnh. Mỗi rollout dùng Generator CPU
    riêng với seed ``seed + rollout_index`` (đánh số rollout từ 1), độc lập RNG
    hành động và hoán vị minibatch của PPO.
    """
    if int(predictor_batch_size) < 1:
        raise ValueError("predictor_batch_size phải dương")
    rollout_index = 0

    def beta_fn(obs):
        nonlocal rollout_index
        if obs.ndim == 0 or obs.shape[0] == 0:
            raise ValueError("rollout obs phải có ít nhất một mẫu")
        with torch.no_grad():
            scores = []
            for chunk in obs.split(int(predictor_batch_size), dim=0):
                u = u_predictor(chunk)
                if not torch.is_tensor(u):
                    u = torch.as_tensor(u, dtype=torch.float32)
                u = _as_1d_float(u, "u").to(device=obs.device)
                if u.shape[0] != chunk.shape[0]:
                    raise ValueError("u phải có một giá trị cho mỗi mẫu trong batch")
                scores.append(u)
            u = torch.cat(scores)
            generator = torch.Generator(device="cpu").manual_seed(int(seed) + rollout_index + 1)
            rollout_index += 1
            perm = torch.randperm(u.shape[0], generator=generator).to(device=u.device)
            beta = beta_from_u(u[perm], beta_min, beta_max)
        return beta.to(device=obs.device, dtype=torch.float32)

    beta_fn.scope = "rollout"
    beta_fn.seed = int(seed)
    beta_fn.predictor_batch_size = int(predictor_batch_size)
    return beta_fn


def _truthy_valid(value):
    return str(value).strip().lower() in ("1", "true")


def _cv_gap(rows):
    """Chênh lệch bỏ-từng-seed giống ``cv_gap`` của Cúc (0/1, hòa lấy trung bình)."""
    y = torch.as_tensor(rows, dtype=torch.float64)
    n = y.shape[0]
    if n < 2:
        return 0.0
    gaps = []
    for k in range(n):
        q = (y.sum(dim=0) - y[k]) / (n - 1)
        top = torch.isclose(q, q.max(), rtol=1e-5, atol=1e-8).to(y.dtype)
        bottom = torch.isclose(q, q.min(), rtol=1e-5, atol=1e-8).to(y.dtype)
        gaps.append(((top / top.sum() - bottom / bottom.sum()) * y[k]).sum())
    value = float(torch.stack(gaps).mean().item())
    # Làm tròn nhiễu số khi hai tập hành động tốt/xấu trùng nhau (D_cv = 0 thật).
    return 0.0 if abs(value) < 1e-12 else value


def branch_aux_targets(states, branches, *, action_count=7, min_sets=1, prior_strength=2.0,
                       weight_metric="D"):
    """Tạo phân phối mục tiêu và trọng số từ dữ liệu bảy nhánh thực.

    Chỉ dùng các bộ đủ ``action_count`` hành động trên cùng ``state_id`` và
    ``continuation_seed``, có ``obs_hash`` khớp ``states.csv``, không bị gián
    đoạn và không mâu thuẫn. Với mỗi trạng thái, ``q`` là tỷ lệ lấy cờ trung bình
    của từng hành động trên các bộ hợp lệ; hàng mục tiêu là ``q / sum(q)``.

    Trọng số phụ thuộc số bộ ``n`` và mức phụ thuộc hành động ``dep``::

        weight = n / (n + prior_strength) * max(dep, 0)

    ``weight_metric='D'`` (mặc định, nhãn chính V2 theo bổ sung giao thức của Cúc)
    dùng ``max(q) - min(q)``; ``'D_cv'`` là chỉ báo phụ dùng chênh lệch
    bỏ-từng-seed. Trạng thái
    không có hành động nào thắng, không đủ ``min_sets`` bộ, không đủ bộ để tính
    ``D_cv``, hoặc có trọng số ``<= 0`` bị loại và ghi lý do trong ``skipped``.
    Hàm không đọc tệp và không dùng thông tin tương lai; trả các tensor đã ngắt
    gradient.
    """
    if action_count < 2:
        raise ValueError("action_count phải lớn hơn 1")
    if min_sets < 1:
        raise ValueError("min_sets phải >= 1")
    if prior_strength < 0:
        raise ValueError("prior_strength phải >= 0")
    if weight_metric not in ("D", "D_cv"):
        raise ValueError("weight_metric phải là 'D' hoặc 'D_cv'")

    state_map = {}
    for state in states:
        if state.get("status", "ok") == "not_reached":
            continue
        sid = str(state["state_id"])
        if sid in state_map:
            raise ValueError(f"state_id trùng: {sid}")
        state_map[sid] = state

    groups, conflicts = {}, set()
    for row in branches:
        sid = str(row.get("state_id", ""))
        if sid not in state_map:
            continue
        state = state_map[sid]
        if not _truthy_valid(row.get("valid", "1")) or str(row.get("stop_reason", "")).strip() == "interrupted":
            continue
        if row.get("obs_hash") and str(row["obs_hash"]) != str(state.get("obs_hash", "")):
            continue
        try:
            seed = int(row["continuation_seed"])
            action = int(row["action"])
            flag = int(row["flag"])
        except (KeyError, TypeError, ValueError):
            continue
        if action not in range(action_count) or flag not in (0, 1):
            continue
        outcome = (flag, str(row.get("end_x", "")), str(row.get("steps_left_used", "")))
        key = (sid, seed)
        actions = groups.setdefault(key, {})
        if action in actions:
            if actions[action]["outcome"] != outcome:
                conflicts.add(key)
            continue
        actions[action] = {"flag": flag, "outcome": outcome}

    ids, targets, weights, qs, ns, ds, d_cvs, skipped = [], [], [], [], [], [], [], {}
    for sid in sorted(state_map):
        complete = []
        for (group_sid, _seed), actions in groups.items():
            if group_sid != sid or (group_sid, _seed) in conflicts:
                continue
            if set(actions) == set(range(action_count)):
                complete.append([actions[a]["flag"] for a in range(action_count)])
        n = len(complete)
        if n == 0:
            skipped[sid] = "no_complete_sets"
            continue
        if n < min_sets:
            skipped[sid] = "fewer_than_min_sets"
            continue
        q = torch.tensor(complete, dtype=torch.float32).mean(dim=0)
        total = q.sum()
        if not torch.isfinite(total) or total <= 0:
            skipped[sid] = "no_positive_q"
            continue
        if weight_metric == "D_cv" and n < 2:
            skipped[sid] = "insufficient_sets_for_cv"
            continue
        target = q / total
        dependence = float(q.max() - q.min())
        d_cv = _cv_gap(complete)
        metric_value = max(d_cv if weight_metric == "D_cv" else dependence, 0.0)
        if metric_value <= 1e-12:
            skipped[sid] = "no_action_preference"
            continue
        weight = float(n / (n + prior_strength) * metric_value) if prior_strength > 0 \
            else float(metric_value)
        if weight <= 0:
            skipped[sid] = "no_action_preference"
            continue
        ids.append(sid)
        targets.append(target.detach())
        weights.append(weight)
        qs.append(q.detach())
        ns.append(n)
        ds.append(dependence)
        d_cvs.append(d_cv)

    if targets:
        target_tensor = torch.stack(targets).to(dtype=torch.float32)
        q_tensor = torch.stack(qs).to(dtype=torch.float32)
    else:
        target_tensor = torch.empty((0, action_count), dtype=torch.float32)
        q_tensor = torch.empty((0, action_count), dtype=torch.float32)
    return {
        "state_ids": ids,
        "target_probs": target_tensor,
        "weights": torch.tensor(weights, dtype=torch.float32),
        "q": q_tensor,
        "sets": torch.tensor(ns, dtype=torch.long),
        "D": torch.tensor(ds, dtype=torch.float32),
        "D_cv": torch.tensor(d_cvs, dtype=torch.float32),
        "skipped": skipped,
    }


def select_aux_targets(targets, k, *, strategy="weighted", seed=0):
    """Chọn ``k`` trạng thái phụ từ kết quả ``branch_aux_targets``.

    ``strategy='targeted'`` lấy trọng số cao nhất (hòa theo thứ tự state_id),
    ``'random'`` lấy đều không hoàn lại, ``'weighted'`` lấy theo trọng số không
    hoàn lại. Trả tensor chỉ số long theo thứ tự chọn.
    """
    n = len(targets["state_ids"])
    if not 0 <= int(k) <= n:
        raise ValueError(f"k phải trong [0, {n}]")
    k = int(k)
    if k == 0:
        return torch.empty((0,), dtype=torch.long)
    if strategy == "targeted":
        order = sorted(range(n), key=lambda i: (-float(targets["weights"][i]), targets["state_ids"][i]))
        return torch.tensor(order[:k], dtype=torch.long)
    generator = torch.Generator(device="cpu").manual_seed(int(seed))
    if strategy == "random":
        return torch.randperm(n, generator=generator)[:k]
    if strategy == "weighted":
        weights = targets["weights"].detach().to(device="cpu", dtype=torch.float32)
        if not torch.isfinite(weights).all() or (weights < 0).any() or weights.sum() <= 0:
            raise ValueError("weights phải hữu hạn, không âm và có tổng dương")
        if int((weights > 0).sum()) < k:
            raise ValueError("không đủ trạng thái có trọng số dương để chọn")
        return torch.multinomial(weights, k, replacement=False, generator=generator)
    raise ValueError("strategy phải là 'targeted', 'random' hoặc 'weighted'")


def aux_batch_from_targets(targets, obs_by_state, indices=None, *, kind="obs"):
    """Ghép ảnh hoặc đặc trưng theo ``state_id`` thành ``aux_batch`` cho cập nhật PPO.

    ``kind='obs'`` tạo khóa ``obs`` (ảnh uint8 hoặc tensor tùy dữ liệu đầu vào);
    ``kind='features'`` tạo khóa ``features`` (float32, ví dụ đặc trưng 512 chiều
    của bộ mã hóa chung đã đóng băng). ``indices`` mặc định là toàn bộ trạng thái.
    """
    if kind not in ("obs", "features"):
        raise ValueError("kind phải là 'obs' hoặc 'features'")
    if indices is None:
        indices = list(range(len(targets["state_ids"])))
    elif torch.is_tensor(indices):
        indices = [int(i) for i in indices.tolist()]
    else:
        indices = [int(i) for i in indices]
    if not indices:
        raise ValueError("indices rỗng")
    selected = []
    for i in indices:
        sid = targets["state_ids"][i]
        if sid not in obs_by_state:
            raise ValueError(f"thiếu dữ liệu cho state_id {sid}")
        selected.append(obs_by_state[sid])
    if kind == "features":
        stacked = torch.stack([torch.as_tensor(array, dtype=torch.float32) for array in selected])
        key = "features"
    else:
        stacked = torch.stack([torch.as_tensor(array) for array in selected])
        key = "obs"
    return {
        key: stacked,
        "target_probs": targets["target_probs"][indices],
        "weights": targets["weights"][indices],
    }


def _functional_forward(model, param_names, params, obs):
    return torch.func.functional_call(model, dict(zip(param_names, params)), (obs,))


def _meta_inner_validation_loss(model, param_names, params, train_batch, val_batch, cfg,
                                beta, inner_lr):
    """Một bước PPO khả vi trên train_batch rồi tính surrogate trên val_batch."""
    logits, values = _functional_forward(model, param_names, params, train_batch["obs"])
    dist = Categorical(logits=logits)
    new_logp = dist.log_prob(train_batch["actions"])
    entropy = dist.entropy()
    beta_vec = beta.expand_as(entropy)
    train_loss, _ = adaptive_ppo_loss(new_logp, entropy, values, train_batch, cfg,
                                      beta_per_sample=beta_vec)
    grads = torch.autograd.grad(train_loss, params, create_graph=True)
    updated = [p - inner_lr * g for p, g in zip(params, grads)]

    val_logits, _ = _functional_forward(model, param_names, updated, val_batch["obs"])
    val_dist = Categorical(logits=val_logits)
    val_logp = val_dist.log_prob(val_batch["actions"])
    val_ratio = (val_logp - val_batch["old_logp"]).exp()
    return clipped_policy_loss(val_ratio, val_batch["advantages"], cfg.clip_coef)


def meta_validation_loss(model, train_batch, val_batch, cfg, beta, inner_lr=1e-2):
    """Giá trị surrogate validation sau một bước PPO khả vi (dùng cho sai phân hữu hạn)."""
    params = [p for p in model.parameters() if p.requires_grad]
    param_names = [n for n, p in model.named_parameters() if p.requires_grad]
    dtype = params[0].dtype if params else torch.float32
    beta_t = torch.tensor(float(beta), dtype=dtype)
    with torch.enable_grad():
        loss = _meta_inner_validation_loss(model, param_names, params, train_batch,
                                           val_batch, cfg, beta_t, inner_lr)
    return float(loss.detach().item())


def meta_beta_gradient(model, train_batch, val_batch, cfg, beta, inner_lr=1e-2):
    """Gradient của surrogate validation sau một bước PPO khả vi theo β.

    Trả về ``(beta_value, grad_value)``. ``train_batch`` và ``val_batch`` cần có
    ``obs, actions, old_logp, advantages`` (train còn cần ``old_values, returns``
    tùy theo ``cfg.clip_vloss``). Đây là phép kiểm trên batch nhỏ; điểm cờ rời rạc
    chỉ dùng để chấm, không truyền gradient qua trò chơi.
    """
    params = [p for p in model.parameters() if p.requires_grad]
    param_names = [n for n, p in model.named_parameters() if p.requires_grad]
    dtype = params[0].dtype if params else torch.float32
    with torch.enable_grad():
        beta_t = torch.tensor(float(beta), dtype=dtype, requires_grad=True)
        val_loss = _meta_inner_validation_loss(model, param_names, params, train_batch,
                                               val_batch, cfg, beta_t, inner_lr)
        grad = torch.autograd.grad(val_loss, beta_t)[0]
    return float(beta_t.item()), float(grad.item())
