"""稀疏专家层对齐引擎（纯标准库实现）。

规则（与对齐页规格一致）：

1. 只统计掩码为 1 的有效行 x。
2. 选专家 e = argmax(xR)，同分时取编号最小者。
   路由按 xR 的**实值**比较：先在高精度 Decimal 下计算各专家相对 0 号专家的
   对数差 Σ_d (x_d R[d][e] - x_d R[d][0])，使 1e17 量级上相差 2 的微差、
   以及大分量相消都不会被双精度舍入吞掉；softmax 再在双精度下按中心化
   对数差计算，保证概率与既有浮点参考一致且不会出现 Inf/NaN。
3. 均衡损失
       L = E * sum_e (入选率_e) * (均概率_e)
   其中入选率_e = 入选数_e / N，均概率_e = 有效行在专家 e 上的平均 softmax 概率。
4. 单专家限额 q = ceil(alpha * N / E)。
5. 放行次序：先按片号升序、片内按有效序升序；每个专家前 q 个有效行入选，
   入选行输出 y = x + p_e(x) * (x W_e)，其中 (x W_e)_j = Σ_i x_i W_e[i][j]
   （标准行向量乘矩阵，W_e 非对称时行列方向不得颠倒）；超额行回退 x（计为丢弃）。
6. 补齐脏值（掩码 0 的行）不参与任何统计，查询时原样返回。
7. 写入前对每个有效行试算其路由专家的输出表达式；若 x + p_e(xW_e) 超出
   双精度有限范围（Inf/NaN），整片面拒绝并抛 MoEError（HTTP 400），
   引擎状态完全不变。

所有增删改在校验 / 试算通过后才提交，出错保证引擎状态不变。

复杂度：每专家一棵随机 treap（键 (片号, 片内有效序)）维护计数与排名，
片号本身另用一棵 treap 维护有序集合；单片增 / 撤 / 查为
O(片内行数 · (D·E + D²) + 片内行数 · log M)，调 α 为 O(E)，
均不随总片数线性增长；仅 state() 列举片号时为 O(S)。
"""

from __future__ import annotations

import math
import random
from decimal import Decimal, getcontext

# 路由用高精度上下文：远高于双精度，足以保住巨量 logits 相消后的微差。
getcontext().prec = 80

# 允许的误差阈值
EPS_SOFT = 1e-9   # 乱序 / 改补齐 / 保序拆合
EPS_WITHDRAW = 1e-12  # 撤片
EPS_SCALE = 1e-12     # x 乘 c>0、R 除 c 的尺度不变性
EPS_EXTREME_REL = 1e-6  # 大尺度输出的相对容差


class MoEError(ValueError):
    """对齐引擎的可校验错误（消息直接展示给页面）。"""


# --------------------------------------------------------------------------- #
# 随机 treap：以键维护计数。用于
#   * 每专家内全局有效序键 (shard_id, within) 的贡献计数 / 前缀排名；
#   * 有序片号集合（键为 shard_id，delta 恒为 1）。
# 插入 / 删除 / 前缀计数均为 O(log M)，不依赖总片数做线性扫描。
# --------------------------------------------------------------------------- #
class _TreapNode:
    __slots__ = ("key", "delta", "priority", "left", "right", "subtree")

    def __init__(self, key, delta, priority):
        self.key = key          # 专家树：(shard_id, within)；片号树：shard_id
        self.delta = delta      # 该键的贡献（一般为 1）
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


def _treap_sorted_keys(root):
    """中序遍历，返回按键升序的键列表（仅 state() 等列举路径使用，O(S)）。"""
    out = []
    stack = []
    cur = root
    while cur is not None or stack:
        while cur is not None:
            stack.append(cur)
            cur = cur.left
        cur = stack.pop()
        out.append(cur.key)
        cur = cur.right
    return out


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
        self.R = []          # D x E，无偏置（float）
        self._R_dec = []     # D x E 的 Decimal 精确值缓存，供稳定路由
        self.W = []          # E 个 D x D
        self.alpha = 0.0
        self.shards = {}     # shard_id -> record
        self._shard_tree = None  # 片号有序 treap（键 = shard_id）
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
        self._R_dec = [[Decimal(v) for v in row] for row in self.R]
        self.W = [[[float(v) for v in row] for row in We] for We in W]
        self.alpha = float(alpha)
        self.D, self.E = D, E
        self._shard_tree = None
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
    # 单行计算：稳定路由 + 标准方向的 x W_e
    # ------------------------------------------------------------------ #
    @staticmethod
    def _softmax_centered(diffs):
        """对已中心化的对数差（最大值为 0，其余 <= 0）做 softmax。

        输入由高精度相对对数差减去最大值后转 float 得到，因此不会出现
        大 logits 直接相减的 Inf-Inf=NaN；最大减常数与整体归一保持
        概率向量稳定。严格大于才更新最大值，配合外部严格 argmax 保证同分取小号。
        """
        m = max(diffs)
        exps = [math.exp(z - m) for z in diffs]
        total = sum(exps)
        inv = 1.0 / total
        return [z * inv for z in exps]

    def _evaluate(self, x):
        """返回 (专家 e, 概率向量 probs)。

        路由按 xR 实值：以 0 号专家为基准，在 Decimal 下逐维计算
        ``x_d R[d][e] - x_d R[d][0]`` 并求和（相同的巨量分量精确相消，
        不会因双精度 ULP 丢失微差）；argmax 用 Decimal 严格比较，
        同分时 e 保持最小下标。softmax 用中心化后的双精度对数差计算。
        """
        D, E = self.D, self.E
        dx = [Decimal(v) for v in x]
        rdec = self._R_dec

        rel = [Decimal(0)] * E  # rel[e] = (xR)_e - (xR)_0
        for e in range(1, E):
            acc = Decimal(0)
            for d in range(D):
                # 先算同维两个乘积之差：相等的巨量公共分量在此精确抵消
                acc += dx[d] * rdec[d][e] - dx[d] * rdec[d][0]
            rel[e] = acc

        m_dec = rel[0]
        e = 0
        for k in range(1, E):
            if rel[k] > m_dec:
                m_dec = rel[k]
                e = k

        # 中心化在高精度侧完成，再转双精度供常规 softmax。
        # 差值恒 <= 0（m_dec 是最大相对对数），超出双精度范围时记为 -inf，
        # 由 _softmax_centered 的 exp(-inf)=0 安全处理，绝不产生 Inf-Inf=NaN。
        centered = []
        for r in rel:
            d = r - m_dec
            try:
                centered.append(float(d))
            except OverflowError:
                centered.append(-math.inf if d < 0 else math.inf)
        probs = self._softmax_centered(centered)
        return e, probs

    def _expert_output(self, x, e, p):
        """标准行向量乘积：(x W_e)_j = Σ_i x_i W_e[i][j]。

        注意输出分量 j 取 W_e 的第 j 列，而非第 j 行——多维非对称 W_e
        下行列方向颠倒会得到错误的放行值。
        """
        D = self.D
        We = self.W[e]
        xW = [0.0] * D
        for j in range(D):
            s = 0.0
            for i in range(D):
                s += x[i] * We[i][j]
            xW[j] = s
        return [x[j] + p * xW[j] for j in range(D)]

    @staticmethod
    def _finite_vector(y):
        return all(isinstance(v, float) and math.isfinite(v) for v in y)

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
        # 1) 全部输入校验（针对原始值，拒绝 NaN/Inf/类型错误）
        self._validate_shard(shard_id, rows, masks)
        norm_rows = [[float(v) for v in row] for row in rows]

        # 2) 纯试算：路由、概率、每行的放行表达式候选值与有限性。
        #    此阶段不触碰任何引擎状态；任一环节失败都不会留下半提交痕迹。
        entries = []
        within = 0
        for idx, (x, m) in enumerate(zip(norm_rows, masks)):
            if m != 1:
                continue
            e, probs = self._evaluate(x)
            y_candidate = self._expert_output(x, e, probs[e])
            if not self._finite_vector(y_candidate):
                bad = next((d for d, v in enumerate(y_candidate)
                            if not math.isfinite(v)), 0)
                raise MoEError(
                    f"片 {shard_id} 第 {idx} 个有效行（片内有效序 {within}）"
                    f"的放行输出 x + p_{e}(xW_{e}) 超出双精度有限范围"
                    f"（第 {bad} 分量为 {y_candidate[bad]}）；"
                    "已拒绝写入，引擎保持原态"
                )
            entries.append({
                "within": within,
                "idx": idx,
                "x": x,
                "e": e,
                "probs": probs,
                "y": y_candidate,
            })
            within += 1
        n_valid = within
        new_n = self.N + n_valid

        # 3) 全部试算通过后才提交：先入专家 treap 与统计，再入片号集合 / 记录
        for ent in entries:
            key = (shard_id, ent["within"])
            self.treaps[ent["e"]] = _treap_insert(
                self.treaps[ent["e"]], key, 1, self._rng
            )
            self.chosen[ent["e"]] += 1
            for k in range(self.E):
                self.prob_sum[k].add(ent["probs"][k])
        self.N = new_n
        # 限额随 N 变化：按当前 treap 的全局序与各专家选择数重算（O(E)）
        self.admitted = self._recompute_admitted()
        self._shard_tree = _treap_insert(
            self._shard_tree, shard_id, 1, self._rng
        )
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

        for ent in rec["entries"]:
            self.treaps[ent["e"]] = _treap_delete(
                self.treaps[ent["e"]], (shard_id, ent["within"])
            )
            self.chosen[ent["e"]] -= 1
            for k in range(self.E):
                self.prob_sum[k].sub(ent["probs"][k])
        self.N -= len(rec["entries"])
        del self.shards[shard_id]
        self._shard_tree = _treap_delete(self._shard_tree, shard_id)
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
        for ent in rec["entries"]:
            within_idx = ent["within"]
            idx = ent["idx"]
            x = ent["x"]
            e = ent["e"]
            probs = ent["probs"]
            rank = _treap_prefix_lt(self.treaps[e], (shard_id, within_idx))
            if rank < quota[e]:
                # 写入时已试算并校验有限；与现算公式一致，直接复用该候选值
                y = list(ent["y"])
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
        self._shard_tree = None
        if self.D:
            self.treaps = [None] * self.E
            self.prob_sum = [_CompSum() for _ in range(self.E)]
            self.chosen = [0] * self.E
            self.admitted = [0] * self.E
        self.N = 0
        return self.state()

    def state(self, include_shards=True):
        """include_shards=False 时跳过 O(S) 的片号中序列举，供热路径使用。"""
        return {
            "D": self.D,
            "E": self.E,
            "alpha": self.alpha if self.R else None,
            "configured": bool(self.R),
            "shard_ids": _treap_sorted_keys(self._shard_tree) if include_shards else None,
            "N": self.N,
        }
