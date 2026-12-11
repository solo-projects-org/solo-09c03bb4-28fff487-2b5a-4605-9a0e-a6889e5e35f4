// 稀疏专家层对齐页前端逻辑（原生 JS，无依赖）
"use strict";

const $ = (id) => document.getElementById(id);
const rawView = $("raw-view");

async function api(method, path, body) {
  const opts = { method, headers: { "Content-Type": "application/json" } };
  if (body !== undefined) opts.body = JSON.stringify(body);
  const resp = await fetch(path, opts);
  const text = await resp.text();
  let data;
  try {
    data = JSON.parse(text);
  } catch {
    rawView.textContent = text;
    throw new Error(`服务返回了无法解析的响应（HTTP ${resp.status}）：${text.slice(0, 120)}`);
  }
  rawView.textContent = JSON.stringify(data, null, 2);
  if (!resp.ok || !data.ok) throw new Error(data.error || `请求失败（HTTP ${resp.status}）`);
  return data;
}

const fmt = (v, digits = 9) => {
  if (v === null || v === undefined) return "—";
  if (typeof v !== "number" || !Number.isFinite(v)) return String(v);
  const abs = Math.abs(v);
  // 大尺度（如 3.5e300）用科学计数法，避免 toFixed 写出几百位整数
  if (abs !== 0 && (abs >= 1e15 || abs < 1e-9)) {
    return v.toExponential(Math.min(digits, 9))
      .replace(/(\.\d*?)0+e/, "$1e")
      .replace(/\.e/, "e");
  }
  return Number(v).toFixed(digits).replace(/\.?0+$/, "");
};

function renderState(state) {
  $("state-bar").textContent = state.configured
    ? `D=${state.D} E=${state.E} α=${state.alpha} | 有效行 N=${state.N} | 片: [${state.shard_ids.join(", ")}]`
    : "未配置（库为空）";
}

async function refreshState() {
  const data = await api("GET", "/api/state");
  renderState(state0(data));
  return data.state;
}
function state0(data) { return data.state; }

// ------------------------------- 配置区 ------------------------------- //
$("btn-apply-config").addEventListener("click", async () => {
  try {
    const R = JSON.parse($("cfg-R").value);
    const W = JSON.parse($("cfg-W").value);
    const alpha = Number($("cfg-alpha").value);
    const data = await api("POST", "/api/config", { R, W, alpha });
    renderState(data.state);
    flash("配置已应用");
  } catch (e) { alert("错误：" + e.message); }
});

$("btn-apply-alpha").addEventListener("click", async () => {
  try {
    const alpha = Number($("cfg-alpha").value);
    const data = await api("POST", "/api/alpha", { alpha });
    renderState(data.state);
    flash("α 已更新（重算限额与放行，开销与总片数无关）");
  } catch (e) { alert("错误：" + e.message); }
});

$("btn-reset").addEventListener("click", async () => {
  if (!confirm("确认撤回全部片？")) return;
  const data = await api("POST", "/api/reset", {});
  renderState(data.state);
  $("stats-view").innerHTML = "";
  $("shard-view").innerHTML = "";
});

// ------------------------------- 片区 ------------------------------- //
function readShardForm() {
  const shard_id = Number($("sh-id").value);
  const rows = JSON.parse($("sh-rows").value);
  const masks = JSON.parse($("sh-masks").value);
  return { shard_id, rows, masks };
}

$("btn-add").addEventListener("click", async () => {
  try {
    const data = await api("POST", "/api/shards", readShardForm());
    renderShard(data.shard);
    await refreshState();
  } catch (e) { alert("错误：" + e.message); }
});

$("btn-withdraw").addEventListener("click", async () => {
  try {
    const id = Number($("sh-id").value);
    const data = await api("DELETE", `/api/shards/${id}`);
    renderState(data.state);
    flash(`片 ${id} 已撤回`);
  } catch (e) { alert("错误：" + e.message); }
});

$("btn-query").addEventListener("click", async () => {
  try {
    const id = Number($("sh-id").value);
    const data = await api("GET", `/api/shards/${id}`);
    renderShard(data.shard);
  } catch (e) { alert("错误：" + e.message); }
});

// ------------------------------- 渲染 ------------------------------- //
function renderStats(stats) {
  const cells = [
    ["有效行 N", stats.N], ["专家数 E", stats.E], ["α", stats.alpha],
    ["均衡损失 L", fmt(stats.loss, 12)],
    ["总丢弃数", stats.total_drops],
    ["各专家限额 q", `[${stats.quota.join(", ")}]`],
  ];
  let html = '<div class="kv">' + cells.map(([k, v]) =>
    `<div class="cell"><div class="k">${k}</div><div class="v">${v}</div></div>`).join("") + "</div>";
  html += `<table><thead><tr>
    <th>专家</th><th>入选数(被选择)</th><th>放行数</th><th>丢弃数</th><th>限额</th>
    <th>入选率(入选数/N)</th><th>均概率(全量/N)</th></tr></thead><tbody>`;
  for (const p of stats.per_expert) {
    html += `<tr><td>e${p.expert}</td><td>${p.chosen}</td><td>${p.admitted}</td>
      <td>${p.dropped}</td><td>${p.quota}</td>
      <td>${fmt(p.admit_rate, 9)}</td><td>${fmt(p.mean_prob, 9)}</td></tr>`;
  }
  html += "</tbody></table>";
  $("stats-view").innerHTML = html;
}

function renderShard(shard) {
  let html = `<p class="hint">片 ${shard.shard_id} · 当前 N=${shard.N} ·
    限额 [${shard.quota.join(", ")}] · 本片丢弃 ${shard.shard_drops}</p>`;
  html += `<table><thead><tr>
    <th>行号</th><th>片内有效序</th><th>专家</th><th>p<sub>e</sub></th>
    <th>状态</th><th>输出</th></tr></thead><tbody>`;
  for (const r of shard.rows) {
    html += `<tr><td>${r.row_index}</td>
      <td>${r.within_valid_index === null ? "—" : r.within_valid_index}</td>
      <td>${r.expert === null ? "—" : "e" + r.expert}</td>
      <td>${r.expert_prob === null ? "—" : fmt(r.expert_prob, 9)}</td>
      <td><span class="badge ${r.status}">${r.status}</span></td>
      <td>[${r.output.map((v) => fmt(v, 9)).join(", ")}]</td></tr>`;
  }
  html += "</tbody></table>";
  $("shard-view").innerHTML = html;
}

function flash(msg) {
  const bar = $("state-bar");
  const old = bar.textContent;
  bar.textContent = msg;
  setTimeout(() => refreshState(), 1500);
}

$("btn-stats").addEventListener("click", async () => {
  try {
    const data = await api("GET", "/api/stats");
    renderStats(data.stats);
  } catch (e) { alert("错误：" + e.message); }
});

// ------------------------------- 自测 ------------------------------- //
const CANON = {
  R: [[500, 499]], W: [[[2]], [[-3]]], alpha: 0.6,
  shard2: { shard_id: 2, rows: [[2], [-1]], masks: [1, 1] },
  shard1: { shard_id: 1, rows: [[1]], masks: [1] },
};

async function resetAndConfig(cfg) {
  await api("POST", "/api/reset", {});
  await api("POST", "/api/config", cfg);
}

function deepClose(a, b, tol) {
  if (typeof a === "number" || typeof b === "number") {
    if (typeof a !== "number" || typeof b !== "number") return false;
    return Math.abs(a - b) <= tol;
  }
  if (Array.isArray(a) || Array.isArray(b)) {
    if (!Array.isArray(a) || !Array.isArray(b) || a.length !== b.length) return false;
    return a.every((v, i) => deepClose(v, b[i], tol));
  }
  return a === b;
}

const TESTS = {
  async canonical() {
    await resetAndConfig({ R: CANON.R, W: CANON.W, alpha: CANON.alpha });
    await api("POST", "/api/shards", CANON.shard2);
    await api("POST", "/api/shards", CANON.shard1);
    const s = (await api("GET", "/api/stats")).stats;
    const sh2 = (await api("GET", "/api/shards/2")).shard;
    const checks = [
      ["损失 ≈ 1.084622 (≤1e-5)", Math.abs(s.loss - 1.084622) <= 1e-5, `loss=${s.loss}`],
      ["总丢弃数 = 1", s.total_drops === 1, `drops=${s.total_drops}`],
      ["0 号专家弃 1", s.per_expert[0].dropped === 1, `e0.dropped=${s.per_expert[0].dropped}`],
      ["2 号片第 0 行回退 [2]", deepClose(sh2.rows[0].output, [2], 1e-12), JSON.stringify(sh2.rows[0].output)],
      ["2 号片第 1 行 ≈ 1.193176 (≤1e-5)",
        Math.abs(sh2.rows[1].output[0] - 1.193176) <= 1e-5, String(sh2.rows[1].output[0])],
    ];
    return checks;
  },

  async order() {
    const cfg = { R: CANON.R, W: CANON.W, alpha: CANON.alpha };
    await resetAndConfig(cfg);
    await api("POST", "/api/shards", CANON.shard2);
    await api("POST", "/api/shards", CANON.shard1);
    const aStats = (await api("GET", "/api/stats")).stats;
    const a2 = (await api("GET", "/api/shards/2")).shard;
    const a1 = (await api("GET", "/api/shards/1")).shard;

    await resetAndConfig(cfg);
    await api("POST", "/api/shards", CANON.shard1);
    await api("POST", "/api/shards", CANON.shard2);
    const bStats = (await api("GET", "/api/stats")).stats;
    const b2 = (await api("GET", "/api/shards/2")).shard;
    const b1 = (await api("GET", "/api/shards/1")).shard;
    return [
      ["乱序到达损失一致 (≤1e-9)", deepClose(aStats.loss, bStats.loss, 1e-9),
        `${aStats.loss} vs ${bStats.loss}`],
      ["丢弃数一致", aStats.total_drops === bStats.total_drops, ""],
      ["各片输出一致 (≤1e-9)",
        deepClose(a2.rows.map((r) => r.output), b2.rows.map((r) => r.output), 1e-9) &&
        deepClose(a1.rows.map((r) => r.output), b1.rows.map((r) => r.output), 1e-9), ""],
    ];
  },

  async padding() {
    const cfg = { R: CANON.R, W: CANON.W, alpha: CANON.alpha };
    await resetAndConfig(cfg);
    await api("POST", "/api/shards", CANON.shard2);
    await api("POST", "/api/shards", CANON.shard1);
    const base = (await api("GET", "/api/stats")).stats;

    await resetAndConfig(cfg);
    // 片 2 前面混入补齐脏值 999，掩码 0；片 1 尾部混入脏值
    await api("POST", "/api/shards", {
      shard_id: 2, rows: [[999], [2], [-1]], masks: [0, 1, 1],
    });
    await api("POST", "/api/shards", {
      shard_id: 1, rows: [[1], [-777]], masks: [1, 0],
    });
    const s = (await api("GET", "/api/stats")).stats;
    const sh2 = (await api("GET", "/api/shards/2")).shard;
    const sh1 = (await api("GET", "/api/shards/1")).shard;
    return [
      ["脏值不改变损失 (≤1e-9)", deepClose(base.loss, s.loss, 1e-9), `${base.loss} vs ${s.loss}`],
      ["脏值不改变丢弃数", base.total_drops === s.total_drops, ""],
      ["有效行 N 仍为 3", s.N === 3, `N=${s.N}`],
      ["脏值原样返回 [999]", deepClose(sh2.rows[0].output, [999], 0), ""],
      ["脏行标记 masked", sh2.rows[0].status === "masked" && sh1.rows[1].status === "masked", ""],
      ["有效行输出不变 (≤1e-9)", deepClose(sh2.rows[1].output, [2], 1e-9) &&
        Math.abs(sh2.rows[2].output[0] - 1.193176) <= 1e-5, ""],
    ];
  },

  async split() {
    const cfg = { R: CANON.R, W: CANON.W, alpha: 0.6 };
    const rows = [[2], [-1], [1], [0.5]];
    await resetAndConfig(cfg);
    await api("POST", "/api/shards", { shard_id: 1, rows, masks: [1, 1, 1, 1] });
    const aStats = (await api("GET", "/api/stats")).stats;
    const aOut = (await api("GET", "/api/shards/1")).shard.rows.map((r) => r.output);

    await resetAndConfig(cfg);
    // 保序拆成两片：片 1（前两行）、片 3（后两行），片号次序保持原序
    await api("POST", "/api/shards", { shard_id: 1, rows: rows.slice(0, 2), masks: [1, 1] });
    await api("POST", "/api/shards", { shard_id: 3, rows: rows.slice(2), masks: [1, 1] });
    const bStats = (await api("GET", "/api/stats")).stats;
    const b1 = (await api("GET", "/api/shards/1")).shard.rows.map((r) => r.output);
    const b3 = (await api("GET", "/api/shards/3")).shard.rows.map((r) => r.output);
    return [
      ["拆合损失一致 (≤1e-9)", deepClose(aStats.loss, bStats.loss, 1e-9),
        `${aStats.loss} vs ${bStats.loss}`],
      ["逐行输出一致 (≤1e-9)", deepClose(aOut, b1.concat(b3), 1e-9), ""],
      ["丢弃数一致", aStats.total_drops === bStats.total_drops, ""],
    ];
  },

  async withdraw() {
    const cfg = { R: CANON.R, W: CANON.W, alpha: CANON.alpha };
    await resetAndConfig(cfg);
    await api("POST", "/api/shards", CANON.shard2);
    await api("POST", "/api/shards", CANON.shard1);
    const before = (await api("GET", "/api/stats")).stats;
    const outBefore = (await api("GET", "/api/shards/2")).shard;

    await api("DELETE", "/api/shards/1");
    await api("POST", "/api/shards", CANON.shard1);  // 原样重入
    const after = (await api("GET", "/api/stats")).stats;
    const outAfter = (await api("GET", "/api/shards/2")).shard;
    await api("DELETE", "/api/shards/1");
    await api("DELETE", "/api/shards/2");
    let emptyErr = "";
    try { await api("GET", "/api/stats"); } catch (e) { emptyErr = e.message; }

    return [
      ["撤后重入损失完全回退 (≤1e-12)", deepClose(before.loss, after.loss, 1e-12),
        `${before.loss} vs ${after.loss}`],
      ["输出完全回退 (≤1e-12)",
        deepClose(outBefore.rows.map((r) => r.output), outAfter.rows.map((r) => r.output), 1e-12), ""],
      ["撤完无有效行报错", /无有效行/.test(emptyErr), emptyErr],
    ];
  },

  async tie() {
    await resetAndConfig({ R: [[0, 0]], W: [[[1]], [[1]]], alpha: 1 });
    await api("POST", "/api/shards", { shard_id: 1, rows: [[1], [2]], masks: [1, 1] });
    const sh = (await api("GET", "/api/shards/1")).shard;
    const s = (await api("GET", "/api/stats")).stats;
    return [
      ["同分两行均取 0 号专家", sh.rows[0].expert === 0 && sh.rows[1].expert === 0,
        `e=${sh.rows[0].expert}, ${sh.rows[1].expert}`],
      ["概率均为 0.5", deepClose(sh.rows[0].expert_prob, 0.5, 1e-12), ""],
      ["限额 1：首放次弃", sh.rows[0].status === "admitted" && sh.rows[1].status === "dropped", ""],
      ["丢弃数 = 1", s.total_drops === 1, ""],
    ];
  },

  async errors() {
    await resetAndConfig({ R: CANON.R, W: CANON.W, alpha: CANON.alpha });
    // 先写入一片合法片作为“原态”基线；每个坏请求都以其发出前的 state 为快照，
    // 避免把基线写入本身算成状态变化（旧实现用测试开头的空库快照，导致恒败）。
    await api("POST", "/api/shards", CANON.shard2);
    const results = [];

    async function expectFail(name, fn, pattern) {
      const before = (await api("GET", "/api/state")).state;
      let msg = "";
      try { await fn(); } catch (e) { msg = e.message; }
      const after = (await api("GET", "/api/state")).state;
      results.push([
        name,
        new RegExp(pattern).test(msg) && JSON.stringify(before) === JSON.stringify(after),
        msg || "未报错！",
      ]);
    }

    await expectFail("重号片报错保原态", async () => {
      await api("POST", "/api/shards", CANON.shard2);
    }, "重号");
    await expectFail("全 0 掩码（无有效行）报错", () =>
      api("POST", "/api/shards", { shard_id: 9, rows: [[1]], masks: [0] }), "无有效行");
    await expectFail("非法掩码报错", () =>
      api("POST", "/api/shards", { shard_id: 9, rows: [[1]], masks: [2] }), "0 或 1");
    await expectFail("非整数片号报错", () =>
      api("POST", "/api/shards", { shard_id: 1.5, rows: [[1]], masks: [1] }), "整数");
    await expectFail("有片时改配报错且配置不变", () =>
      api("POST", "/api/config", { R: [[1, 1]], W: [[[1]], [[1]]], alpha: 1 }), "禁止改配");
    await expectFail("非法 α 报错", () =>
      api("POST", "/api/alpha", { alpha: -1 }), "alpha");
    await expectFail("撤回不存在片报错", () =>
      api("DELETE", "/api/shards/999"), "不存在");
    await expectFail("查询不存在片报错", () =>
      api("GET", "/api/shards/999"), "不存在");
    await expectFail("超大输出溢出报 400 保原态", () =>
      // CANON 的 W_0=[[2]]：x=1e308 时 x·W_0=2e308 溢出双精度，写入前试算拒绝
      api("POST", "/api/shards", {
        shard_id: 308, rows: [[1e308]], masks: [1],
      }), "双精度");
    return results;
  },

  async extreme() {
    const R = [[1e17, 1e17], [1, 3]];
    const W = [[[0, 2], [0, 0]], [[0, 4], [1, 0]]];
    await resetAndConfig({ R, W, alpha: 1 });
    const d1 = await api("POST", "/api/shards", {
      shard_id: 1, rows: [[1, 1], [1, -1]], masks: [1, 1],
    });
    const r0 = d1.shard.rows[0];
    const r1 = d1.shard.rows[1];
    const st1 = (await api("GET", "/api/stats")).stats;
    const d2 = await api("POST", "/api/shards", {
      shard_id: 2, rows: [[1e300, 1]], masks: [1],
    });
    const y2 = d2.shard.rows[0].output;
    const snap = (await api("GET", "/api/state")).state;
    let overflowMsg = "";
    try {
      await api("POST", "/api/shards", {
        shard_id: 3, rows: [[1e308, 1]], masks: [1],
      });
    } catch (e) { overflowMsg = e.message; }
    const after = (await api("GET", "/api/state")).state;
    await api("DELETE", "/api/shards/2");
    const stAfter = await api("GET", "/api/stats");
    return [
      ["首行 [1,1] 按 xR 实值选 e1（大分量相消微差）", r0.expert === 1,
        `expert=${r0.expert}`],
      ["次行 [1,-1] 选 e0", r1.expert === 0, `expert=${r1.expert}`],
      ["首行输出 [1.880797, 4.523188] (≤1e-5)",
        Math.abs(r0.output[0] - 1.880797) <= 1e-5 &&
        Math.abs(r0.output[1] - 4.523188) <= 1e-5,
        JSON.stringify(r0.output)],
      ["片1 损 1 弃 0（loss≈1，drops=0）",
        Math.abs(st1.loss - 1) <= 1e-12 && st1.total_drops === 0,
        `loss=${st1.loss} drops=${st1.total_drops}`],
      ["片2 [1e300,1] 出 [1e300, 3.523188e300] (相对≤1e-6)",
        y2[0] === 1e300 &&
        Math.abs(y2[1] - 3.523188e300) / 3.523188e300 <= 1e-6,
        JSON.stringify(y2)],
      ["片3 [1e308,1] 报 400（双精度溢出）", /双精度/.test(overflowMsg), overflowMsg],
      ["溢出拒绝后状态保原态（N=3, 片[1,2]）",
        JSON.stringify(snap) === JSON.stringify(after) &&
        after.N === 3 && after.shard_ids.join(",") === "1,2",
        JSON.stringify(after)],
      ["撤片后损失有限、无 NaN 残留",
        stAfter.ok && Number.isFinite(stAfter.stats.loss),
        String(stAfter.stats && stAfter.stats.loss)],
    ];
  },

  async alpha() {
    await resetAndConfig({ R: [[1, 0]], W: [[[1]], [[1]]], alpha: 0.6 });
    await api("POST", "/api/shards", {
      shard_id: 1, rows: [[1], [2], [3], [4]], masks: [1, 1, 1, 1],
    });
    const s1 = (await api("GET", "/api/stats")).stats;
    const out1 = (await api("GET", "/api/shards/1")).shard;
    await api("POST", "/api/alpha", { alpha: 10 });
    const s2 = (await api("GET", "/api/stats")).stats;
    const out2 = (await api("GET", "/api/shards/1")).shard;
    return [
      ["α=0.6 限额 ⌈1.2⌉=2，弃 2", s1.quota[0] === 2 && s1.total_drops === 2,
        `q=${s1.quota[0]}, drops=${s1.total_drops}`],
      ["调 α 后限额放开、弃 0", s2.total_drops === 0, `drops=${s2.total_drops}`],
      ["原超额行被追补为入选", out1.rows[2].status === "dropped" && out2.rows[2].status === "admitted", ""],
      ["入选输出 x + p·xW（首行 = 1+sigmoid(1)）",
        deepClose(out2.rows[0].output, [1 + 1 / (1 + Math.exp(-1))], 1e-12),
        JSON.stringify(out2.rows[0].output)],
    ];
  },
};

const TEST_ORDER = ["canonical", "order", "padding", "split", "withdraw", "tie", "errors", "alpha", "extreme"];
const TEST_NAMES = {
  canonical: "题面样例", order: "乱序到达等价", padding: "补齐脏值不占名额",
  split: "保序拆合一致", withdraw: "撤片精确回退", tie: "同分取小号",
  errors: "报错保原态", alpha: "调 α 重放行", extreme: "题面极端多维/大尺度",
};

async function runTest(name) {
  const checks = await TESTS[name]();
  const pass = checks.every(([, ok]) => ok);
  return { name, pass, checks };
}

function renderTestResult(r) {
  const div = document.createElement("div");
  div.className = "test-item " + (r.pass ? "pass" : "fail");
  const lines = r.checks.map(([label, ok, detail]) =>
    `<div class="${ok ? "test-ok" : "test-fail"}">${ok ? "✓" : "✗"} ${label}</div>` +
    (detail && !ok ? `<div class="detail">${detail}</div>` : "")
  ).join("");
  div.innerHTML = `<div><b>${TEST_NAMES[r.name]}</b> —
    <span class="${r.pass ? "test-ok" : "test-fail"}">${r.pass ? "全部通过" : "存在失败"}</span></div>${lines}`;
  return div;
}

document.querySelectorAll("button[data-test]").forEach((btn) => {
  btn.addEventListener("click", async () => {
    const which = btn.dataset.test;
    const view = $("test-view");
    view.innerHTML = "";
    try {
      if (which === "all") {
        for (const name of TEST_ORDER) view.appendChild(renderTestResult(await runTest(name)));
      } else {
        view.appendChild(renderTestResult(await runTest(which)));
      }
    } catch (e) {
      view.innerHTML = `<div class="test-item fail"><span class="test-fail">自测中断：${e.message}</span></div>`;
    } finally {
      // 自测会在服务端重置 / 写入 / 撤回多片，结束后必须把顶栏同步到最终真实状态
      refreshState().catch(() => {});
    }
  });
});

refreshState().catch(() => {});
