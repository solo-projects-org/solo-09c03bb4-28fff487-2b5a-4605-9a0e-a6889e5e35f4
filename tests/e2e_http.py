"""端到端自测：通过 HTTP API 复刻前端 8 个极端样例场景。"""

import json
import math
import urllib.request
import urllib.error

BASE = "http://127.0.0.1:8000"
PASS, FAILS = 0, []


def call(method, path, body=None):
    req = urllib.request.Request(
        BASE + path, method=method,
        data=json.dumps(body).encode() if body is not None else None,
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req) as r:
            return json.load(r)
    except urllib.error.HTTPError as e:
        return json.load(e)


def check(name, ok, detail=""):
    global PASS
    if ok:
        PASS += 1
        print(f"  ✓ {name}")
    else:
        FAILS.append((name, detail))
        print(f"  ✗ {name} {detail}")


def reset_cfg(R, W, alpha):
    call("POST", "/api/reset", {})
    call("POST", "/api/config", {"R": R, "W": W, "alpha": alpha})


def close(a, b, tol):
    if isinstance(a, list):
        return len(a) == len(b) and all(close(x, y, tol) for x, y in zip(a, b))
    return abs(a - b) <= tol


R, W = [[500, 499]], [[[2]], [[-3]]]

# 1. 题面
reset_cfg(R, W, 0.6)
call("POST", "/api/shards", {"shard_id": 2, "rows": [[2], [-1]], "masks": [1, 1]})
call("POST", "/api/shards", {"shard_id": 1, "rows": [[1]], "masks": [1]})
s = call("GET", "/api/stats")["stats"]
sh2 = call("GET", "/api/shards/2")["shard"]
print("[1] 题面样例")
check("损失≈1.084622", abs(s["loss"] - 1.084622) <= 1e-5, str(s["loss"]))
check("总丢弃=1", s["total_drops"] == 1)
check("e0 弃 1", s["per_expert"][0]["dropped"] == 1)
check("片2 行0 回退[2]", close(sh2["rows"][0]["output"], [2], 1e-12))
check("片2 行1≈1.193176", abs(sh2["rows"][1]["output"][0] - 1.193176) <= 1e-5)

# 2. 乱序等价
print("[2] 乱序到达等价")
reset_cfg(R, W, 0.6)
call("POST", "/api/shards", {"shard_id": 1, "rows": [[1]], "masks": [1]})
call("POST", "/api/shards", {"shard_id": 2, "rows": [[2], [-1]], "masks": [1, 1]})
s2 = call("GET", "/api/stats")["stats"]
check("损失一致 ≤1e-9", abs(s["loss"] - s2["loss"]) <= 1e-9)
check("丢弃一致", s["total_drops"] == s2["total_drops"])

# 3. 补齐脏值
print("[3] 补齐脏值不占名额")
reset_cfg(R, W, 0.6)
call("POST", "/api/shards", {"shard_id": 2, "rows": [[999], [2], [-1]], "masks": [0, 1, 1]})
call("POST", "/api/shards", {"shard_id": 1, "rows": [[1], [-777]], "masks": [1, 0]})
s3 = call("GET", "/api/stats")["stats"]
sh3 = call("GET", "/api/shards/2")["shard"]
check("损失不变 ≤1e-9", abs(s3["loss"] - s["loss"]) <= 1e-9)
check("N=3", s3["N"] == 3)
check("脏值原样返回", close(sh3["rows"][0]["output"], [999], 0))
check("脏行 masked", sh3["rows"][0]["status"] == "masked")

# 4. 保序拆合
print("[4] 保序拆合一致")
rows = [[2], [-1], [1], [0.5]]
reset_cfg(R, W, 0.6)
call("POST", "/api/shards", {"shard_id": 1, "rows": rows, "masks": [1, 1, 1, 1]})
a = call("GET", "/api/stats")["stats"]
aout = [r["output"] for r in call("GET", "/api/shards/1")["shard"]["rows"]]
reset_cfg(R, W, 0.6)
call("POST", "/api/shards", {"shard_id": 1, "rows": rows[:2], "masks": [1, 1]})
call("POST", "/api/shards", {"shard_id": 3, "rows": rows[2:], "masks": [1, 1]})
b = call("GET", "/api/stats")["stats"]
bout = ([r["output"] for r in call("GET", "/api/shards/1")["shard"]["rows"]]
        + [r["output"] for r in call("GET", "/api/shards/3")["shard"]["rows"]])
check("拆合损失 ≤1e-9", abs(a["loss"] - b["loss"]) <= 1e-9)
check("逐行输出 ≤1e-9", close(aout, bout, 1e-9))

# 5. 撤片精确
print("[5] 撤片精确回退")
reset_cfg(R, W, 0.6)
call("POST", "/api/shards", {"shard_id": 2, "rows": [[2], [-1]], "masks": [1, 1]})
call("POST", "/api/shards", {"shard_id": 1, "rows": [[1]], "masks": [1]})
before = call("GET", "/api/stats")["stats"]["loss"]
call("DELETE", "/api/shards/1")
call("POST", "/api/shards", {"shard_id": 1, "rows": [[1]], "masks": [1]})
after = call("GET", "/api/stats")["stats"]["loss"]
check("撤后重入损失 ≤1e-12", abs(before - after) <= 1e-12, f"{before} vs {after}")
call("DELETE", "/api/shards/1")
call("DELETE", "/api/shards/2")
empty = call("GET", "/api/stats")
check("空库报错", not empty["ok"] and "无有效行" in empty["error"])

# 6. 同分取小号
print("[6] 同分取小号")
reset_cfg([[0, 0]], [[[1]], [[1]]], 1)
call("POST", "/api/shards", {"shard_id": 1, "rows": [[1], [2]], "masks": [1, 1]})
sh = call("GET", "/api/shards/1")["shard"]
check("均取 e0", sh["rows"][0]["expert"] == 0 and sh["rows"][1]["expert"] == 0)
check("概率 0.5", abs(sh["rows"][0]["expert_prob"] - 0.5) <= 1e-12)
check("首放次弃", sh["rows"][0]["status"] == "admitted" and sh["rows"][1]["status"] == "dropped")

# 7. 报错保原态
print("[7] 报错保原态")
reset_cfg(R, W, 0.6)
call("POST", "/api/shards", {"shard_id": 5, "rows": [[2], [-1]], "masks": [1, 1]})
snap = call("GET", "/api/state")["state"]
bad_cases = [
    ("POST", "/api/shards", {"shard_id": 5, "rows": [[1]], "masks": [1]}, "重号"),
    ("POST", "/api/shards", {"shard_id": 9, "rows": [[1]], "masks": [0]}, "无有效行"),
    ("POST", "/api/shards", {"shard_id": 9, "rows": [[1]], "masks": [2]}, "0 或 1"),
    ("POST", "/api/shards", {"shard_id": 1.5, "rows": [[1]], "masks": [1]}, "整数"),
    ("POST", "/api/config", {"R": [[1, 1]], "W": [[[1]], [[1]]], "alpha": 1}, "禁止改配"),
    ("POST", "/api/alpha", {"alpha": -1}, "alpha"),
    ("DELETE", "/api/shards/999", None, "不存在"),
    ("GET", "/api/shards/999", None, "不存在"),
]
all_kept = True
for m, p, b, pat in bad_cases:
    r = call(m, p, b)
    if r.get("ok") or pat not in r.get("error", ""):
        all_kept = False
        print("   未预期:", r)
check("8 类非法请求全部拒绝", all_kept)
check("状态完全不变", call("GET", "/api/state")["state"] == snap)

# 8. 调 alpha
print("[8] 调 α 重放行")
reset_cfg([[1, 0]], [[[1]], [[1]]], 0.6)
call("POST", "/api/shards", {"shard_id": 1, "rows": [[1], [2], [3], [4]], "masks": [1, 1, 1, 1]})
s1 = call("GET", "/api/stats")["stats"]
o1 = call("GET", "/api/shards/1")["shard"]
call("POST", "/api/alpha", {"alpha": 10})
s2 = call("GET", "/api/stats")["stats"]
o2 = call("GET", "/api/shards/1")["shard"]
check("α=.6 限额2 弃2", s1["quota"][0] == 2 and s1["total_drops"] == 2)
check("α=10 弃0", s2["total_drops"] == 0)
check("超额行追补", o1["rows"][2]["status"] == "dropped" and o2["rows"][2]["status"] == "admitted")
expect = 1 + 1 / (1 + math.exp(-1))
check("输出 x+p·xW", abs(o2["rows"][0]["output"][0] - expect) <= 1e-12)

# 9. 题面极端多维 / 大尺度 / 溢出 400 保原态
print("[9] 多维非对称 W、大尺度稳定路由与溢出拒绝")
R9 = [[1e17, 1e17], [1, 3]]
W9 = [[[0, 2], [0, 0]], [[0, 4], [1, 0]]]
reset_cfg(R9, W9, 1)
r = call("POST", "/api/shards",
         {"shard_id": 1, "rows": [[1, 1], [1, -1]], "masks": [1, 1]})
check("片1 写入成功", r.get("ok"), str(r)[:300])
sh1 = r.get("shard", {})
rows1 = sh1.get("rows", [])
check("首行 [1,1] 按实值选 e1", bool(rows1) and rows1[0].get("expert") == 1,
      str(rows1[:1]))
check("次行 [1,-1] 选 e0", len(rows1) > 1 and rows1[1].get("expert") == 0,
      str(rows1[1:2]))
check("片1 两行均放行（弃 0）",
      all(x.get("status") == "admitted" for x in rows1) and sh1.get("shard_drops") == 0,
      str([(x.get("status"), x.get("expert")) for x in rows1]))
y0 = rows1[0].get("output", [])
check("首行输出 [1.880797, 4.523188] (≤1e-5)",
      len(y0) == 2 and abs(y0[0] - 1.880797) <= 1e-5
      and abs(y0[1] - 4.523188) <= 1e-5, str(y0))
s9 = call("GET", "/api/stats").get("stats", {})
check("片1 损失=1 且总丢弃=0",
      abs(s9.get("loss", 0) - 1.0) <= 1e-12 and s9.get("total_drops") == 0,
      f"loss={s9.get('loss')} drops={s9.get('total_drops')}")

r2 = call("POST", "/api/shards",
          {"shard_id": 2, "rows": [[1e300, 1]], "masks": [1]})
check("片2 [1e300,1] 写入成功", r2.get("ok"), str(r2)[:300])
y2 = r2.get("shard", {}).get("rows", [{}])[0].get("output", [])
check("片2 输出 [1e300, 3.523188e300] (相对≤1e-6)",
      len(y2) == 2 and y2[0] == 1e300
      and abs(y2[1] - 3.523188e300) / 3.523188e300 <= 1e-6, str(y2))

snap9 = call("GET", "/api/state")["state"]
r3 = call("POST", "/api/shards",
          {"shard_id": 3, "rows": [[1e308, 1]], "masks": [1]})
check("片3 [1e308,1] 溢出返回 400 且原因明确",
      (not r3.get("ok")) and "双精度" in r3.get("error", ""), str(r3))
check("片3 失败后 state 完全保原态", call("GET", "/api/state")["state"] == snap9)
call("DELETE", "/api/shards/2")
s_after = call("GET", "/api/stats")
check("撤片后损失有限（无 NaN 残留）",
      s_after.get("ok") and math.isfinite(s_after["stats"]["loss"]),
      str(s_after)[:200])

print(f"\n通过 {PASS} 项，失败 {len(FAILS)} 项")
if FAILS:
    raise SystemExit(1)
