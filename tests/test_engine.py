"""MoE 对齐引擎单元测试（标准库 unittest，python -I 可运行）。"""

import math
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.engine import (  # noqa: E402
    EPS_SCALE,
    EPS_SOFT,
    EPS_WITHDRAW,
    MoEEngine,
    MoEError,
)

CANON_R = [[500, 499]]
CANON_W = [[[2]], [[-3]]]


def canon_engine():
    eng = MoEEngine(CANON_R, CANON_W, 0.6)
    eng.add_shard(2, [[2], [-1]], [1, 1])
    eng.add_shard(1, [[1]], [1])
    return eng


class TestCanonical(unittest.TestCase):
    def test_canonical_numbers(self):
        eng = canon_engine()
        stats = eng.stats()
        self.assertAlmostEqual(stats["loss"], 1.084622, delta=1e-5)
        self.assertEqual(stats["total_drops"], 1)
        self.assertEqual(stats["per_expert"][0]["dropped"], 1)
        out = eng.shard_output(2)
        self.assertEqual(out["rows"][0]["status"], "dropped")
        self.assertEqual(out["rows"][0]["output"], [2.0])
        self.assertAlmostEqual(out["rows"][1]["output"][0], 1.193176, delta=1e-5)
        self.assertEqual(out["rows"][1]["status"], "admitted")
        self.assertEqual(out["rows"][1]["expert"], 1)

    def test_loss_formula_manual(self):
        eng = canon_engine()
        stats = eng.stats()
        # 手算（规格口径）：
        #   入选率_e   = 入选（被选择）数_e / N
        #   均概率_e   = 所有有效行在 e 上的 softmax 概率分量之和 / N
        #   L = E * sum_e rate_e * mean_e
        p = lambda x: 1.0 / (1.0 + math.exp(-x))  # softmax(xR) 两专家 logits 差 x
        p0_2, p0_1, p0_m1 = p(2), p(1), p(-1)
        N = 3
        mean0 = (p0_2 + p0_1 + p0_m1) / N
        mean1 = ((1 - p0_2) + (1 - p0_1) + (1 - p0_m1)) / N
        rate0, rate1 = 2 / N, 1 / N
        expected = 2 * (rate0 * mean0 + rate1 * mean1)
        self.assertAlmostEqual(stats["loss"], expected, delta=1e-12)
        self.assertAlmostEqual(stats["per_expert"][0]["mean_prob"], mean0, delta=1e-12)
        self.assertAlmostEqual(stats["per_expert"][1]["mean_prob"], mean1, delta=1e-12)
        self.assertAlmostEqual(stats["per_expert"][0]["admit_rate"], rate0, delta=1e-12)

    def test_quota_ceil(self):
        eng = canon_engine()
        self.assertEqual(eng.stats()["quota"], [1, 1])  # ceil(0.6*3/2)=1


class TestInvariants(unittest.TestCase):
    def _cfg(self, **over):
        cfg = dict(R=CANON_R, W=CANON_W, alpha=0.6)
        cfg.update(over)
        return cfg

    def test_order_independence(self):
        a = MoEEngine(CANON_R, CANON_W, 0.6)
        a.add_shard(2, [[2], [-1]], [1, 1])
        a.add_shard(1, [[1]], [1])
        b = MoEEngine(CANON_R, CANON_W, 0.6)
        b.add_shard(1, [[1]], [1])
        b.add_shard(2, [[2], [-1]], [1, 1])
        self.assertAlmostEqual(a.stats()["loss"], b.stats()["loss"], delta=EPS_SOFT)
        self.assertEqual(a.stats()["total_drops"], b.stats()["total_drops"])
        for sid in (1, 2):
            oa = [r["output"] for r in a.shard_output(sid)["rows"]]
            ob = [r["output"] for r in b.shard_output(sid)["rows"]]
            for xa, xb in zip(oa, ob):
                for va, vb in zip(xa, xb):
                    self.assertAlmostEqual(va, vb, delta=EPS_SOFT)

    def test_padding_ignored(self):
        base = canon_engine()
        eng = MoEEngine(CANON_R, CANON_W, 0.6)
        eng.add_shard(2, [[999], [2], [-1]], [0, 1, 1])
        eng.add_shard(1, [[1], [-777]], [1, 0])
        self.assertEqual(eng.stats()["N"], 3)
        self.assertAlmostEqual(base.stats()["loss"], eng.stats()["loss"], delta=EPS_SOFT)
        self.assertEqual(base.stats()["total_drops"], eng.stats()["total_drops"])
        sh2 = eng.shard_output(2)
        self.assertEqual(sh2["rows"][0]["status"], "masked")
        self.assertEqual(sh2["rows"][0]["output"], [999.0])

    def test_split_merge(self):
        rows = [[2], [-1], [1], [0.5], [3]]
        a = MoEEngine(CANON_R, CANON_W, 0.6)
        a.add_shard(1, rows, [1] * 5)
        b = MoEEngine(CANON_R, CANON_W, 0.6)
        b.add_shard(1, rows[:2], [1, 1])
        b.add_shard(3, rows[2:], [1, 1, 1])
        self.assertAlmostEqual(a.stats()["loss"], b.stats()["loss"], delta=EPS_SOFT)
        out_a = [r["output"] for r in a.shard_output(1)["rows"]]
        out_b = ([r["output"] for r in b.shard_output(1)["rows"]]
                 + [r["output"] for r in b.shard_output(3)["rows"]])
        for xa, xb in zip(out_a, out_b):
            for va, vb in zip(xa, xb):
                self.assertAlmostEqual(va, vb, delta=EPS_SOFT)

    def test_withdraw_exact(self):
        eng = canon_engine()
        before_loss = eng.stats()["loss"]
        before_out = [r["output"] for r in eng.shard_output(2)["rows"]]
        eng.withdraw_shard(1)
        eng.add_shard(1, [[1]], [1])
        self.assertAlmostEqual(before_loss, eng.stats()["loss"], delta=EPS_WITHDRAW)
        after_out = [r["output"] for r in eng.shard_output(2)["rows"]]
        for xa, xb in zip(before_out, after_out):
            for va, vb in zip(xa, xb):
                self.assertAlmostEqual(va, vb, delta=EPS_WITHDRAW)
        eng.withdraw_shard(1)
        eng.withdraw_shard(2)
        with self.assertRaises(MoEError):
            eng.stats()
        self.assertEqual(eng.N, 0)
        # 重新加入后损失仍与首次一致
        eng.add_shard(2, [[2], [-1]], [1, 1])
        eng.add_shard(1, [[1]], [1])
        self.assertAlmostEqual(before_loss, eng.stats()["loss"], delta=EPS_WITHDRAW)

    def test_tie_picks_smallest(self):
        eng = MoEEngine([[0, 0]], [[[1]], [[1]]], 1.0)
        eng.add_shard(1, [[1], [2]], [1, 1])
        out = eng.shard_output(1)
        self.assertEqual([r["expert"] for r in out["rows"]], [0, 0])
        self.assertAlmostEqual(out["rows"][0]["expert_prob"], 0.5, delta=1e-12)
        self.assertEqual(out["rows"][0]["status"], "admitted")
        self.assertEqual(out["rows"][1]["status"], "dropped")

    def test_alpha_change_readmits(self):
        eng = MoEEngine([[1, 0]], [[[1]], [[1]]], 0.6)
        eng.add_shard(1, [[1], [2], [3], [4]], [1, 1, 1, 1])
        self.assertEqual(eng.stats()["quota"], [2, 2])
        self.assertEqual(eng.stats()["total_drops"], 2)
        eng.set_alpha(10)
        self.assertEqual(eng.stats()["total_drops"], 0)
        out = eng.shard_output(1)
        # 首行 x=1：p=sigmoid(1)，W=1，输出 x + p·xW = 1 + p
        p1 = 1.0 / (1.0 + math.exp(-1.0))
        self.assertAlmostEqual(out["rows"][0]["output"][0], 1.0 + p1, delta=1e-12)
        self.assertEqual(out["rows"][0]["status"], "admitted")
        # 调 α 不改变路由概率本身
        self.assertAlmostEqual(out["rows"][0]["expert_prob"], p1, delta=1e-12)


class TestErrorsAtomicity(unittest.TestCase):
    def setUp(self):
        self.eng = canon_engine()
        self.snapshot = self._snapshot()

    def _snapshot(self):
        return {
            "N": self.eng.N,
            "shards": sorted(self.eng.shards.keys()),
            "loss": self.eng.stats()["loss"],
            "chosen": list(self.eng.chosen),
            "admitted": list(self.eng.admitted),
        }

    def _assert_unchanged(self):
        now = self._snapshot()
        self.assertEqual(now["shards"], self.snapshot["shards"])
        self.assertEqual(now["N"], self.snapshot["N"])
        self.assertEqual(now["chosen"], self.snapshot["chosen"])
        self.assertEqual(now["admitted"], self.snapshot["admitted"])
        self.assertAlmostEqual(now["loss"], self.snapshot["loss"], delta=1e-12)

    def test_duplicate_shard(self):
        with self.assertRaises(MoEError):
            self.eng.add_shard(2, [[1]], [1])
        self._assert_unchanged()

    def test_all_masked(self):
        with self.assertRaises(MoEError):
            self.eng.add_shard(9, [[1]], [0])
        self._assert_unchanged()

    def test_bad_mask(self):
        with self.assertRaises(MoEError):
            self.eng.add_shard(9, [[1]], [2])
        self._assert_unchanged()

    def test_non_integer_id(self):
        with self.assertRaises(MoEError):
            self.eng.add_shard(1.5, [[1]], [1])
        self._assert_unchanged()

    def test_bad_dimension(self):
        with self.assertRaises(MoEError):
            self.eng.add_shard(9, [[1, 2]], [1])
        self._assert_unchanged()

    def test_non_finite(self):
        with self.assertRaises(MoEError):
            self.eng.add_shard(9, [[float("nan")]], [1])
        self._assert_unchanged()

    def test_withdraw_missing(self):
        with self.assertRaises(MoEError):
            self.eng.withdraw_shard(999)
        self._assert_unchanged()

    def test_query_missing(self):
        with self.assertRaises(MoEError):
            self.eng.shard_output(999)
        self._assert_unchanged()

    def test_config_while_shards(self):
        with self.assertRaises(MoEError):
            self.eng.configure([[1, 1]], [[[1]], [[1]]], 1.0)
        self._assert_unchanged()

    def test_bad_alpha(self):
        with self.assertRaises(MoEError):
            self.eng.set_alpha(0)
        with self.assertRaises(MoEError):
            self.eng.set_alpha(-0.1)
        self._assert_unchanged()

    def test_empty_library_errors(self):
        eng = MoEEngine()
        with self.assertRaises(MoEError):
            eng.stats()
        with self.assertRaises(MoEError):
            eng.add_shard(1, [[1]], [1])


class TestMultiDimensional(unittest.TestCase):
    def test_d2_e3_routing_and_output(self):
        # D=2, E=3；构造 R 让 (1,0) -> e0, (0,1) -> e2，无同分干扰
        R = [[10, -10, -10], [-10, -10, 10]]
        W = [
            [[1, 0], [0, 1]],     # e0: 恒等
            [[0, 1], [1, 0]],     # e1: 交换
            [[2, 0], [0, 3]],     # e2
        ]
        eng = MoEEngine(R, W, 1.0)  # q = ceil(N/3)
        eng.add_shard(7, [[1, 0], [0, 1], [1, 0]], [1, 1, 1])
        out = eng.shard_output(7)
        self.assertEqual(out["rows"][0]["expert"], 0)
        self.assertEqual(out["rows"][2]["expert"], 0)
        self.assertEqual(out["rows"][1]["expert"], 2)
        # e0 限额 1：首行 (1,0) 入选，第三行丢弃回退
        self.assertEqual(out["rows"][0]["status"], "admitted")
        self.assertEqual(out["rows"][2]["status"], "dropped")
        self.assertEqual(out["rows"][2]["output"], [1.0, 0.0])
        # e2 第一行入选，p≈1（logits 差 20，残差 ~1e-9）：x + p(xW2) ≈ (0,4)
        self.assertAlmostEqual(out["rows"][1]["output"][0], 0.0, delta=1e-7)
        self.assertAlmostEqual(out["rows"][1]["output"][1], 4.0, delta=1e-7)
        stats = eng.stats()
        self.assertEqual(stats["total_drops"], 1)
        self.assertEqual(sum(p["chosen"] for p in stats["per_expert"]), 3)


class TestScaling(unittest.TestCase):
    def test_many_shards_math_stable(self):
        # 500 片 × 20 行，验证 treap 计数与线性参考一致、撤片误差 ≤1e-12。
        # R 取温和尺度：logits 差恰为 x（-5..5），softmax 不会下溢成 one-hot。
        scale_R = [[1, 0]]
        eng = MoEEngine(scale_R, CANON_W, 0.6)
        ref_chosen = [0, 0]
        rows_cache = {}
        for sid in range(500):
            rows = [[float((sid * 7 + k) % 11 - 5)] for k in range(20)]
            masks = [1 if k % 5 else 0 for k in range(20)]  # 含补齐行
            rows_cache[sid] = (rows, masks)
            eng.add_shard(sid, rows, masks)
            for k, m in enumerate(masks):
                if m == 1:
                    x = rows[k][0]
                    e = 0 if x >= 0 else 1  # logits 差 x：x>0 -> e0，x<0 -> e1，x=0 同分取 e0
                    ref_chosen[e] += 1
        self.assertEqual(eng.chosen, ref_chosen)
        stats = eng.stats()
        self.assertEqual(sum(p["chosen"] for p in stats["per_expert"]), eng.N)

        # 线性参考算损失
        N = eng.N
        quota = eng.stats()["quota"]
        all_items = []  # (sid, within, e)
        for sid in range(500):
            rows, masks = rows_cache[sid]
            within = 0
            for k, m in enumerate(masks):
                if m == 1:
                    x = rows[k][0]
                    e = 0 if x >= 0 else 1
                    all_items.append((sid, within, e, x))
                    within += 1
        seen = [0, 0]
        ref_admitted = [0, 0]
        prob_sum = [0.0, 0.0]
        for sid, within, e, x in all_items:
            p1 = 1.0 / (1.0 + math.exp(-x))
            prob_sum[0] += p1            # 每个有效行向所有专家贡献概率分量
            prob_sum[1] += 1.0 - p1
            if seen[e] < quota[e]:
                ref_admitted[e] += 1
            seen[e] += 1
        # 规格：入选率 = 入选(被选择)数/N；均概率 = 全量概率和/N
        ref_loss = 2 * sum(
            (ref_chosen[e] / N) * (prob_sum[e] / N) for e in range(2)
        )
        self.assertEqual(eng.admitted, ref_admitted)
        self.assertAlmostEqual(stats["loss"], ref_loss, delta=1e-9)

        # 撤一半片后再重入，损失精确回退
        before = eng.stats()["loss"]
        for sid in range(0, 500, 2):
            eng.withdraw_shard(sid)
        for sid in range(0, 500, 2):
            rows, masks = rows_cache[sid]
            eng.add_shard(sid, rows, masks)
        self.assertAlmostEqual(eng.stats()["loss"], before, delta=EPS_WITHDRAW)

    def test_single_shard_ops_sublinear(self):
        # 复杂度结构验证：单片增撤/查片/调 α 的 treap 访问深度为 O(log M)，
        # 这里通过 2000 片规模下操作仍快速完成做冒烟（不做硬性计时断言）。
        eng = MoEEngine(CANON_R, CANON_W, 0.6)
        for sid in range(2000):
            eng.add_shard(sid, [[float(sid % 7 - 3)]], [1])
        eng.set_alpha(0.3)
        eng.set_alpha(0.9)
        out = eng.shard_output(1000)
        self.assertEqual(len(out["rows"]), 1)
        eng.withdraw_shard(1000)
        self.assertNotIn(1000, eng.shards)


class TestQuotaAndReadmission(unittest.TestCase):
    def test_quota_ceil_boundary(self):
        # E=2：alpha*N/E 的进一取整边界
        eng = MoEEngine([[1, 0]], [[[1]], [[1]]], 1.0)
        eng.add_shard(1, [[1], [2], [3]], [1, 1, 1])  # N=3 -> ceil(1.5)=2
        self.assertEqual(eng.stats()["quota"], [2, 2])
        eng.add_shard(2, [[4]], [1])                  # N=4 -> ceil(2.0)=2
        self.assertEqual(eng.stats()["quota"], [2, 2])
        eng.add_shard(3, [[5]], [1])                  # N=5 -> ceil(2.5)=3
        self.assertEqual(eng.stats()["quota"], [3, 3])

    def test_withdraw_shrinks_quota_and_re_drops(self):
        # 撤片使 N 变小、限额收缩，原先放行的行应重新变为丢弃
        eng = MoEEngine([[1, 0]], [[[1]], [[1]]], 1.0)
        eng.add_shard(1, [[1], [2], [3], [4]], [1, 1, 1, 1])  # N=4, q=2
        out1 = eng.shard_output(1)
        self.assertEqual([r["status"] for r in out1["rows"]],
                         ["admitted", "admitted", "dropped", "dropped"])
        eng.add_shard(2, [[5]], [1])                          # N=5, q=3 -> 追补一行
        out1b = eng.shard_output(1)
        self.assertEqual(out1b["rows"][2]["status"], "admitted")
        eng.withdraw_shard(2)                                 # 回 N=4, q=2
        out1c = eng.shard_output(1)
        self.assertEqual([r["status"] for r in out1c["rows"]],
                         ["admitted", "admitted", "dropped", "dropped"])
        self.assertEqual(eng.stats()["total_drops"], 2)

    def test_negative_and_zero_alpha_rejected(self):
        eng = MoEEngine([[1, 0]], [[[1]], [[1]]], 1.0)
        for bad in (0, -2, float("inf"), float("nan")):
            with self.assertRaises(MoEError):
                eng.set_alpha(bad)
        with self.assertRaises(MoEError):
            MoEEngine([[1, 0]], [[[1]], [[1]]], 0)

    def test_bad_config_shapes(self):
        with self.assertRaises(MoEError):
            MoEEngine([], [[[1]]], 1.0)
        with self.assertRaises(MoEError):
            MoEEngine([[1, 0]], [[[1]]], 1.0)       # W 专家数与 E 不符
        with self.assertRaises(MoEError):
            MoEEngine([[1, 0]], [[[1, 0]], [[0, 1]]], 1.0)  # W 维度与 D 不符
        with self.assertRaises(MoEError):
            MoEEngine([[1, "x"]], [[[1]], [[1]]], 1.0)      # 非数值


class TestPromptExtremeStable(unittest.TestCase):
    """题面给出的多维非对称 W / 大尺度样例与尺度不变性。"""

    R = [[1e17, 1e17], [1, 3]]
    W = [[[0, 2], [0, 0]], [[0, 4], [1, 0]]]

    def _shard1(self):
        eng = MoEEngine(self.R, self.W, 1.0)
        out = eng.add_shard(1, [[1, 1], [1, -1]], [1, 1])
        return eng, out

    def test_shard1_routing_orientation_loss(self):
        eng, out = self._shard1()
        rows = out["rows"]
        # 巨量公共项 1e17 上的 +2/-2 微差必须按实值恢复：
        # [1,1] 的 xR=[1e17+1,1e17+3] -> e1；[1,-1] -> e0
        self.assertEqual([r["expert"] for r in rows], [1, 0])
        self.assertEqual([r["status"] for r in rows], ["admitted", "admitted"])
        stats = eng.stats()
        self.assertAlmostEqual(stats["loss"], 1.0, delta=1e-12)
        self.assertEqual(stats["total_drops"], 0)
        self.assertEqual(stats["per_expert"][0]["chosen"], 1)
        self.assertEqual(stats["per_expert"][1]["chosen"], 1)

        p2 = 1.0 / (1.0 + math.exp(-2.0))  # sigmoid(2)
        y0 = rows[0]["output"]
        # 标准方向 (x W_1) = [1, 4]，故 y = [1+p, 1+4p] = [1.880797, 4.523188]
        self.assertAlmostEqual(y0[0], 1.880797, delta=1e-5)
        self.assertAlmostEqual(y0[1], 4.523188, delta=1e-5)
        self.assertAlmostEqual(y0[0], 1.0 + p2, delta=1e-12)
        self.assertAlmostEqual(y0[1], 1.0 + 4.0 * p2, delta=1e-12)

        # 第二行 [1,-1] 路由 e0；(x W_0) = [0, 2]
        y1 = rows[1]["output"]
        self.assertAlmostEqual(y1[0], 1.0, delta=1e-12)
        self.assertAlmostEqual(y1[1], -1.0 + 2.0 * p2, delta=1e-12)

    def test_shard2_large_scale_output(self):
        eng, _ = self._shard1()
        out2 = eng.add_shard(2, [[1e300, 1]], [1])
        row = out2["rows"][0]
        self.assertEqual(row["expert"], 1)
        self.assertEqual(row["status"], "admitted")
        self.assertAlmostEqual(row["expert_prob"],
                               1.0 / (1.0 + math.exp(-2.0)), delta=1e-12)
        y = row["output"]
        self.assertEqual(y[0], 1e300)
        self.assertLess(abs(y[1] - 3.523188e300) / 3.523188e300, 1e-6)
        self.assertTrue(all(math.isfinite(v) for v in y))

    def test_shard3_overflow_rejected_and_state_kept(self):
        eng, _ = self._shard1()
        eng.add_shard(2, [[1e300, 1]], [1])
        snap = {
            "shards": sorted(eng.shards),
            "N": eng.N,
            "chosen": list(eng.chosen),
            "admitted": list(eng.admitted),
            "loss": eng.stats()["loss"],
            "prob": [cs.value() for cs in eng.prob_sum],
        }
        with self.assertRaises(MoEError) as ctx:
            eng.add_shard(3, [[1e308, 1]], [1])
        self.assertIn("双精度", str(ctx.exception))
        # 400 语义对应 MoEError；提交前试算失败 -> 原态
        self.assertEqual(sorted(eng.shards), [1, 2])
        self.assertEqual(eng.N, 3)
        self.assertEqual(eng.chosen, snap["chosen"])
        self.assertEqual(eng.admitted, snap["admitted"])
        self.assertAlmostEqual(eng.stats()["loss"], snap["loss"], delta=1e-12)
        for cs, v in zip(eng.prob_sum, snap["prob"]):
            self.assertAlmostEqual(cs.value(), v, delta=1e-12)
        # 撤片后不得残留 NaN
        eng.withdraw_shard(2)
        self.assertTrue(math.isfinite(eng.stats()["loss"]))
        self.assertEqual(sorted(eng.shards), [1])

    def test_scale_invariance_x_times_c_R_div_c(self):
        rows = [[1, 1], [1, -1]]

        def run(R, rs):
            eng = MoEEngine(self.R if R is None else R, self.W, 1.0)
            eng.add_shard(1, rs, [1, 1])
            out = eng.shard_output(1)
            return ([r["expert"] for r in out["rows"]],
                    [r["probs"] for r in out["rows"]],
                    eng.stats()["loss"])

        e_base, p_base, l_base = run(self.R, rows)
        for c in (0.5, 2.0, 1e3, 1e-3, 1e10, 1e-10, 1e17, 1e-17):
            R2 = [[v / c for v in row] for row in self.R]
            rows2 = [[v * c for v in x] for x in rows]
            e2, p2, l2 = run(R2, rows2)
            self.assertEqual(e_base, e2, f"c={c}: expert {e_base} -> {e2}")
            for pa, pb in zip(p_base, p2):
                drift = max(abs(a - b) for a, b in zip(pa, pb))
                self.assertLessEqual(drift, EPS_SCALE,
                                     f"c={c} prob drift={drift}")
            self.assertLessEqual(abs(l_base - l2), EPS_SCALE,
                                 f"c={c} loss drift {l_base} vs {l2}")

    def test_asymmetric_w_standard_row_vector_orientation(self):
        # D=2,E=1：W=[[0,4],[1,0]]，x=[1,1] 的标准 xW=[1,4]
        # （旧实现按行取分量会错成 [4,1]）；E=1 时 p=1。
        eng = MoEEngine([[0], [0]], [self.W[1]], 1.0)
        out = eng.add_shard(1, [[1, 1]], [1])
        row = out["rows"][0]
        self.assertEqual(row["expert"], 0)
        self.assertEqual(row["expert_prob"], 1.0)
        self.assertEqual(row["output"], [2.0, 5.0])


class TestShardOrderScaling(unittest.TestCase):
    def test_reverse_order_many_shards_stays_fast_and_sorted(self):
        import time
        s_count = 4000
        eng = MoEEngine([[1, 0]], [[[1]], [[1]]], 0.6)
        t0 = time.perf_counter()
        for sid in range(s_count - 1, -1, -1):  # 逆序写入
            eng.add_shard(sid, [[float(sid % 7 - 3)]], [1])
        add_dt = time.perf_counter() - t0
        self.assertEqual(eng.state()["shard_ids"], list(range(s_count)))
        # 片号有序结构必须是对数 treap，而不是线性移位的 list
        self.assertIsNotNone(eng._shard_tree)
        self.assertLess(add_dt, 5.0, f"逆序写入 {s_count} 片耗时 {add_dt:.2f}s")

        t0 = time.perf_counter()
        for sid in range(0, s_count, 7):
            eng.withdraw_shard(sid)
        wd_dt = time.perf_counter() - t0
        self.assertLess(wd_dt, 5.0, f"批量撤片耗时 {wd_dt:.2f}s")

        t0 = time.perf_counter()
        for _ in range(200):
            eng.set_alpha(0.3 + (_ % 5) * 0.1)
        alpha_dt = (time.perf_counter() - t0) / 200
        self.assertLess(alpha_dt, 0.01, f"调 α 单次 {alpha_dt*1e6:.0f}us")

        out = eng.shard_output(s_count - 1)
        self.assertEqual(len(out["rows"]), 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
