"""稀疏专家层对齐引擎（纯标准库实现）。

规则（与对齐页规格一致）：

1. 只统计掩码为 1 的有效行 x。
2. 选专家 e = argmax(softmax(xR))，同分时取编号最小者。
3. 均衡损失
       L = E * sum_e (入选率_e) * (均概率_e)
   其中入选率_e = 入选数_e / N，均概率_e = 有效行在专家 e 上的平均 softmax 概率。
4. 单专家限额 q = ceil(alpha * N / E)。
5. 放行次序：先按片号升序、片内按有效序升序；每个专家前 q 个有效行入选，
   入选行输出 x + p_e(x) * (x W_e)，超额行回退 x（计为丢弃）。
6. 补齐脏值（掩码 0 的行）不参与任何统计，查询时原样返回。

所有增删改在校验通过后才提交，出错保证引擎状态不变。
"""

from __future__ import annotations

import bisect
import math
import random

# 允许的误差阈值
EPS_SOFT = 1e-9   # 乱序 / 改补齐 / 保序拆合
EPS_WITHDRAW = 1e-12  # 撤片


class MoEError(ValueError):
    """对齐引擎的可校验错误（消息直接展示给页面）。"""


# --------------------------------------------------------------------------- #
# 随机 treap：以专家内全局有效序键存储每片对该专家的贡献计数。
# 插入 / 删除 / 前缀计数均为 O(log M)，不依赖总片数做线性扫描。
# --------------------------------------------------------------------------- #
class _TreapNode:
    __slots__ = ("key", "delta", "priority", "left", "right", "subtree")

    def __init__(self, key, delta, priority):
        self.key = key          # (shard_id, within) —— 专家内全局有效序
        self.delta = delta      # 该 (片, 片内有效序) 选择本专家的行数（一般为 1）
        self.priority = priority
        self.left = None
        self.right = None
        self.subtree = delta    # 子树 delta 之和


def _node_sum(node):
    return node.subtree if node is not None else 0


def _update(node):
    node.subtree = node.delta + _node_sum(node.left) + _node_sum(node.right)
    return node


def _merge(a, b):
    if a is None:
        return b
    if b is None:
        return a
    if a.priority > b.priority:
        a.right = _merge(a.right, b)
        return _update(a)
    b.left = _merge(a, b.left)
    return _update(b)


def _split(root, key):
    """按 key 分裂：左半 key <= 给定 key，右半 key > 给定 key。"""
    if root is None:
        return None, None
    if root.key <= key:
        left, right = _split(root.right, key)
        root.right = left
        return _update(root), right
    left, right = _split(root.left, key)
    root.left = right
    return left, _update(root)


def _treap_insert(root, key, delta, rng):
    if root is None:
        return _TreapNode(key, delta, rng.getrandbits(64))
    if key == root.key:
        root.delta += delta
        return _update(root)
    if key < root.key:
        root.left = _treap_insert(root.left, key, delta, rng)
        if root.left.priority > root.priority:
            a = root.left
            root.left = a.right
            a.right = _update(root)
            return _update(a)
    else:
        root.right = _treap_insert(root.right, key, delta, rng)
        if root.right.priority > root.priority:
            a = root.right
            root.right = a.left
            a.left = _update(root)
            return _update(a)
    return _update(root)


def _treap_delete(root, key):
    if root is None:
        return None
    if key < root.key:
        root.left = _treap_delete(root.left, key)
        return _update(root)
    if key > root.key:
        root.right = _treap_delete(root.right, key)
        return _update(root)
    return _merge(root.left, root.right)


def _treap_prefix_lt(root, key):
    """统计严格小于 key 的 delta 之和（即本行在本专家入选序中的 0 基排名）。"""
    total = 0
    cur = root
    while cur is not None:
        if key <= cur.key:
            cur = cur.left
        else:
            total += _node_sum(cur.left) + cur.delta
            cur = cur.right
    return total


# --------------------------------------------------------------------------- #
# Kahan 补偿求和：撤片后重算的误差远小于 1e-12，且不随总片数线性累积。
# --------------------------------------------------------------------------- #
class _CompSum:
    __slots__ = ("s", "c")

    def __init__(self):
        self.s = 0.0
        self.c = 0.0

    def add(self, v):
        y = v - self.c
        t = self.s + y
        self.c = (t - self.s) - y
        self.s = t

    def sub(self, v):
        self.add(-v)

    def value(self):
        return self.s


# --------------------------------------------------------------------------- #
# 核心引擎
# --------------------------------------------------------------------------- #
class MoEEngine:
    def __init__(self, R=None, W=None, alpha=None):
        self._rng = random.Random(20261210)
        self.D = 0
        self.E = 0
        self.R = []          # D x E，无偏置
        self.W = []          # E 个 D x D
        self.alpha = 0.0
        self.shards = {}     # shard_id -> record
        self._shard_order = []  # 始终有序的片号列表（bisect 维护，state() 无需排序）
        self.treaps = []     # 每专家一棵 treap
        self.prob_sum = []   # 每专家概率补偿和
        self.chosen = [0] * 0  # 每专家被选择的有效行数
        self.admitted = [0] * 0  # 每专家入选行数
        self.N = 0
        if R is not None or W is not None or alpha is not None:
            self.configure(R, W, alpha)

    # ------------------------------------------------------------------ #
    # 校验工具
    # ------------------------------------------------------------------ #
    @staticmethod
    def _is_finite_number(v):
        if isinstance(v, bool):
            return False
        if isinstance(v, int):
            return True
        if isinstance(v, float):
            return math.isfinite(v)
        return False

    @classmethod
    def _validate_matrix(cls, mat, rows, cols, name):
        if not isinstance(mat, list) or len(mat) != rows:
            raise MoEError(f"{name} 必须是 {rows} 行的矩阵")
        for i, row in enumerate(mat):
            if not isinstance(row, list) or len(row) != cols:
                raise MoEError(f"{name} 第 {i} 行必须含 {cols} 个数")
            for j, v in enumerate(row):
                if not cls._is_finite_number(v):
                    raise MoEError(f"{name}[{i}][{j}] 必须是有限数")

    def _require_config(self):
        if not self.R:
            raise MoEError("库为空：请先配置 R、W_e 与 alpha")

    # ------------------------------------------------------------------ #
    # 配置
    # ------------------------------------------------------------------ #
    def configure(self, R, W, alpha):
        """全量替换 R / W / alpha。必须在无有效片时调用，保证撤片可精确回退。"""
        if not isinstance(R, list) or not R or not isinstance(R[0], list) or not R[0]:
            raise MoEError("R 必须是非空的 D×E 矩阵")
        D, E = len(R), len(R[0])
        self._validate_matrix(R, D, E, "R")
        if not isinstance(W, list) or len(W) != E:
            raise MoEError(f"W 必须含 {E} 个专家矩阵 W_e")
        for e in range(E):
            self._validate_matrix(W[e], D, D, f"W_{e}")
        if not self._is_finite_number(alpha) or alpha <= 0:
            raise MoEError("alpha 必须是正数")

        if self.shards:
            raise MoEError("库中存在有效片时禁止改配：请先撤回全部片")

        # 全部校验通过后才提交
        self.R = [[float(v) for v in row] for row in R]
        self.W = [[[float(v) for v in row] for row in We] for We in W]
        self.alpha = float(alpha)
        self.D, self.E = D, E
        self.treaps = [None] * E
        self.prob_sum = [_CompSum() for _ in range(E)]
        self.chosen = [0] * E
        self.admitted = [0] * E
        self.N = 0
        return self.state()

    def set_alpha(self, alpha):
        self._require_config()
        if not self._is_finite_number(alpha) or alpha <= 0:
            raise MoEError("alpha 必须是正数")
        self.alpha = float(alpha)
        # 仅限额变化：treap 全局序不变，按新 q 重算入选数，O(E) 与总片数无关
        self.admitted = self._recompute_admitted()
        return self.state(include_shards=False)

    # ------------------------------------------------------------------ #
    # 单行计算
    # ------------------------------------------------------------------ #
    @staticmethod
    def _softmax_strict(logits):
        """最大减常数 softmax；同分天然落到最小下标（严格大于才更新）。

        先求指数之和再整体归一，保证每行概率向量在浮点上严格和为 1，
        避免逐元素先除后加在长序列累积下产生漂移。
        """
        m = max(logits)
        exps = [math.exp(z - m) for z in logits]
        total = sum(exps)
        inv = 1.0 / total
        return [z * inv for z in exps]

    def _evaluate(self, x):
        """返回 (专家 e, 概率向量 probs, 各专家 logits)。"""
        D, E = self.D, self.E
        logits = [0.0] * E
        for e in range(E):
            s = 0.0
            for d in range(D):
                s += x[d] * self.R[d][e]   # (xR)_e = sum_d x_d R[d][e]
            logits[e] = s
        probs = self._softmax_strict(logits)
        e = 0
        for k in range(1, E):
            if probs[k] > probs[e]:
                e = k
        return e, probs, logits

    def _expert_output(self, x, e, p):
        D = self.D
        We = self.W[e]
        xW = [0.0] * D
        for i in range(D):
            row = We[i]
            s = 0.0
            for j in range(D):
                s += x[j] * row[j]  # (x W_e)_i = sum_j x_j W_e[i][j]
            xW[i] = s
        return [x[d] + p * xW[d] for d in range(D)]

    # ------------------------------------------------------------------ #
    # 片的校验（出错不改动任何状态）
    # ------------------------------------------------------------------ #
    def _validate_shard(self, shard_id, rows, masks):
        if isinstance(shard_id, bool) or not isinstance(shard_id, int):
            raise MoEError("片号必须是整数")
        if shard_id in self.shards:
            raise MoEError(f"片号 {shard_id} 重号")
        if not isinstance(rows, list) or not rows:
            raise MoEError("片必须含至少一行")
        D = self.D
        for i, row in enumerate(rows):
            if not isinstance(row, list) or len(row) != D:
                raise MoEError(f"第 {i} 行必须是长度 {D} 的向量")
            for j, v in enumerate(row):
                if not self._is_finite_number(v):
                    raise MoEError(f"rows[{i}][{j}] 必须是有限数")
        if not isinstance(masks, list) or len(masks) != len(rows):
            raise MoEError("掩码长度必须与行数一致，取值为 0/1")
        for i, m in enumerate(masks):
            if m not in (0, 1) or isinstance(m, bool):
                raise MoEError(f"masks[{i}] 必须是 0 或 1")
        if not any(m == 1 for m in masks):
            raise MoEError("该片无有效行（掩码全为 0）")

    # ------------------------------------------------------------------ #
    # 写入 / 撤回
    # ------------------------------------------------------------------ #
    def add_shard(self, shard_id, rows, masks):
        self._require_config()
        norm_rows = [[float(v) for v in row] for row in rows]
        self._validate_shard(shard_id, norm_rows, masks)

        entries = []      # (within, row_index, x, e, probs)
        within = 0
        for idx, (x, m) in enumerate(zip(norm_rows, masks)):
            if m != 1:
                continue
            e, probs, _ = self._evaluate(x)
            entries.append((within, idx, x, e, probs))
            within += 1
        n_valid = within

        # 先在临时 treap 上试算每个新行在本专家全局序中的 0 基排名。
        # 限额取决于提交后的全局 N，因此入选判定必须在全部行入树后统一进行。
        tmp_roots = list(self.treaps)
        ranks = {}
        for within_idx, _idx, _x, e, _probs in entries:
            key = (shard_id, within_idx)
            ranks[key] = _treap_prefix_lt(tmp_roots[e], key)
            tmp_roots[e] = _treap_insert(
                tmp_roots[e], key, 1, self._rng
            )

        new_n = self.N + n_valid

        # 提交
        self.treaps = tmp_roots
        for within_idx, idx, x, e, probs in entries:
            self.chosen[e] += 1
            # 均概率口径：每个有效行向“所有专家”各贡献其 softmax 概率分量
            for k in range(self.E):
                self.prob_sum[k].add(probs[k])
        self.N = new_n
        # 限额随 N 变化：按当前 treap 的全局序重算各专家入选数（O(E)，与片数无关）
        self.admitted = self._recompute_admitted()
        bisect.insort(self._shard_order, shard_id)
        self.shards[shard_id] = {
            "rows": norm_rows,
            "masks": list(masks),
            "entries": entries,
        }
        return self.shard_output(shard_id)

    def withdraw_shard(self, shard_id):
        self._require_config()
        if isinstance(shard_id, bool) or not isinstance(shard_id, int):
            raise MoEError("片号必须是整数")
        rec = self.shards.get(shard_id)
        if rec is None:
            raise MoEError(f"片号 {shard_id} 不存在，无法撤回")

        for within_idx, idx, x, e, probs in rec["entries"]:
            self.treaps[e] = _treap_delete(self.treaps[e], (shard_id, within_idx))
            self.chosen[e] -= 1
            for k in range(self.E):
                self.prob_sum[k].sub(probs[k])
        self.N -= len(rec["entries"])
        del self.shards[shard_id]
        pos = bisect.bisect_left(self._shard_order, shard_id)
        if pos < len(self._shard_order) and self._shard_order[pos] == shard_id:
            self._shard_order.pop(pos)
        # 重算入选：限额只依赖 N，逐专家按当前 treap 前 q 名计数
        self.admitted = self._recompute_admitted()
        if self.N == 0:
            # 空库时把浮点补偿残差清零，保证撤干净后损失严格为 0 态
            for cs in self.prob_sum:
                cs.s, cs.c = 0.0, 0.0
        return self.state(include_shards=False)

    def _recompute_admitted(self):
        quota = self._quota(self.N)
        out = [0] * self.E
        for e, root in enumerate(self.treaps):
            out[e] = min(quota[e], self.chosen[e]) if root is not None else 0
        return out

    # ------------------------------------------------------------------ #
    # 限额 / 指标
    # ------------------------------------------------------------------ #
    def _quota(self, n):
        # 相对容差吸收 ceil 边界上的浮点表示误差
        raw = self.alpha * n / self.E
        q = math.ceil(raw - 1e-12 * max(1.0, abs(raw)))
        return [max(1, q) for _ in range(self.E)]

    def stats(self):
        self._require_config()
        if self.N == 0:
            raise MoEError("无有效行：当前没有任何掩码为 1 的行")
        E, N = self.E, self.N
        quota = self._quota(N)
        loss = 0.0
        per_expert = []
        for e in range(E):
            mean_p = self.prob_sum[e].value() / N          # 均概率：所有有效行概率分量 / N
            rate = self.chosen[e] / N                      # 入选率：入选（被选择）数 / N
            loss += rate * mean_p
            per_expert.append({
                "expert": e,
                "chosen": self.chosen[e],
                "admitted": self.admitted[e],
                "dropped": self.chosen[e] - self.admitted[e],
                "quota": quota[e],
                "mean_prob": mean_p,
                "admit_rate": rate,
            })
        loss *= E
        total_drops = sum(p["dropped"] for p in per_expert)
        return {
            "N": N,
            "E": E,
            "D": self.D,
            "alpha": self.alpha,
            "quota": quota,
            "loss": loss,
            "total_drops": total_drops,
            "per_expert": per_expert,
        }

    def shard_output(self, shard_id):
        self._require_config()
        if isinstance(shard_id, bool) or not isinstance(shard_id, int):
            raise MoEError("片号必须是整数")
        rec = self.shards.get(shard_id)
        if rec is None:
            raise MoEError(f"片号 {shard_id} 不存在")

        # 撤片 / 调 alpha 后入选状态可能变化，按当前限额重算本片每一行
        quota = self._quota(self.N)
        rows_out = []
        n_dropped_in_shard = 0
        for within_idx, idx, x, e, probs in rec["entries"]:
            rank = _treap_prefix_lt(self.treaps[e], (shard_id, within_idx))
            if rank < quota[e]:
                y = self._expert_output(x, e, probs[e])
                status = "admitted"
            else:
                y = list(x)
                status = "dropped"
                n_dropped_in_shard += 1
            rows_out.append({
                "row_index": idx,
                "within_valid_index": within_idx,
                "expert": e,
                "expert_prob": probs[e],
                "probs": probs,
                "status": status,
                "output": y,
            })
        result_rows = [None] * len(rec["rows"])
        detail_by_idx = {r["row_index"]: r for r in rows_out}
        for idx, (x, m) in enumerate(zip(rec["rows"], rec["masks"])):
            if m == 1:
                result_rows[idx] = detail_by_idx[idx]
            else:
                result_rows[idx] = {
                    "row_index": idx,
                    "within_valid_index": None,
                    "expert": None,
                    "expert_prob": None,
                    "probs": None,
                    "status": "masked",
                    "output": list(x),  # 补齐脏值原样返回
                }
        return {
            "shard_id": shard_id,
            "N": self.N,
            "quota": quota,
            "shard_drops": n_dropped_in_shard,
            "rows": result_rows,
        }

    # ------------------------------------------------------------------ #
    def reset(self):
        self.shards.clear()
        self._shard_order = []
        if self.D:
            self.treaps = [None] * self.E
            self.prob_sum = [_CompSum() for _ in range(self.E)]
            self.chosen = [0] * self.E
            self.admitted = [0] * self.E
        self.N = 0
        return self.state()

    def state(self, include_shards=True):
        """include_shards=False 时跳过 O(S) 的片号拷贝，供热路径使用。"""
        return {
            "D": self.D,
            "E": self.E,
            "alpha": self.alpha if self.R else None,
            "configured": bool(self.R),
            "shard_ids": list(self._shard_order) if include_shards else None,
            "N": self.N,
        }
