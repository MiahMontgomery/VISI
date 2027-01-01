const els = {
  authGate: document.getElementById("authGate"),
  authTitle: document.getElementById("authTitle"),
  authSubtitle: document.getElementById("authSubtitle"),
  setupForm: document.getElementById("setupForm"),
  setupPassword: document.getElementById("setupPassword"),
  setupPasswordConfirm: document.getElementById("setupPasswordConfirm"),
  verifySetupForm: document.getElementById("verifySetupForm"),
  totpQrImg: document.getElementById("totpQrImg"),
  totpSecretDisplay: document.getElementById("totpSecretDisplay"),
  otpauthLink: document.getElementById("otpauthLink"),
  initialIngestBox: document.getElementById("initialIngestBox"),
  initialIngestDisplay: document.getElementById("initialIngestDisplay"),
  verifyTotpInput: document.getElementById("verifyTotpInput"),
  loginForm: document.getElementById("loginForm"),
  loginPassword: document.getElementById("loginPassword"),
  loginTotp: document.getElementById("loginTotp"),
  authMessage: document.getElementById("authMessage"),
  dashboardView: document.getElementById("dashboardView"),
  syncNowBtn: document.getElementById("syncNowBtn"),
  logoutBtn: document.getElementById("logoutBtn"),
  toastBar: document.getElementById("toastBar"),
  kpiNetWorth: document.getElementById("kpiNetWorth"),
  kpiMonth: document.getElementById("kpiMonth"),
  kpiCash: document.getElementById("kpiCash"),
  kpiInvestments: document.getElementById("kpiInvestments"),
  kpiSpend: document.getElementById("kpiSpend"),
  kpiEarnings: document.getElementById("kpiEarnings"),
  kpiUndeposited: document.getElementById("kpiUndeposited"),
  kpiTaxReserve: document.getElementById("kpiTaxReserve"),
  markDepositedBtn: document.getElementById("markDepositedBtn"),
  markTaxMovedBtn: document.getElementById("markTaxMovedBtn"),
  budgetList: document.getElementById("budgetList"),
  autoBuildBudgetsBtn: document.getElementById("autoBuildBudgetsBtn"),
  budgetForm: document.getElementById("budgetForm"),
  budgetCategory: document.getElementById("budgetCategory"),
  budgetLimit: document.getElementById("budgetLimit"),
  runFullAuditBtn: document.getElementById("runFullAuditBtn"),
  applyRecommendedBtn: document.getElementById("applyRecommendedBtn"),
  auditSummaryRow: document.getElementById("auditSummaryRow"),
  categoryBreakdownList: document.getElementById("categoryBreakdownList"),
  topMerchantsList: document.getElementById("topMerchantsList"),
  recurringList: document.getElementById("recurringList"),
  merchantRuleForm: document.getElementById("merchantRuleForm"),
  rulePattern: document.getElementById("rulePattern"),
  ruleCategory: document.getElementById("ruleCategory"),
  txForm: document.getElementById("txForm"),
  txKind: document.getElementById("txKind"),
  txAmount: document.getElementById("txAmount"),
  txMerchant: document.getElementById("txMerchant"),
  txCategory: document.getElementById("txCategory"),
  alertsList: document.getElementById("alertsList"),
  proposalsList: document.getElementById("proposalsList"),
  execModeTag: document.getElementById("execModeTag"),
  modeBadge: document.getElementById("modeBadge"),
  holdingsBody: document.getElementById("holdingsBody"),
  targetsForm: document.getElementById("targetsForm"),
  targetInput: document.getElementById("targetInput"),
  txBody: document.getElementById("txBody"),
  snaptradeStatus: document.getElementById("snaptradeStatus"),
  connectSnaptradeBtn: document.getElementById("connectSnaptradeBtn"),
  simplefinStatus: document.getElementById("simplefinStatus"),
  simplefinForm: document.getElementById("simplefinForm"),
  simplefinToken: document.getElementById("simplefinToken"),
  wiseStatus: document.getElementById("wiseStatus"),
  wiseForm: document.getElementById("wiseForm"),
  wiseToken: document.getElementById("wiseToken"),
  csvForm: document.getElementById("csvForm"),
  csvFile: document.getElementById("csvFile"),
  rotateIngestBtn: document.getElementById("rotateIngestBtn"),
  rotatedTokenBox: document.getElementById("rotatedTokenBox"),
  settingsForm: document.getElementById("settingsForm"),
  setTaxRate: document.getElementById("setTaxRate"),
  setLargePurchase: document.getElementById("setLargePurchase"),
  setBankClose: document.getElementById("setBankClose"),
  setBankLead: document.getElementById("setBankLead"),
  setMaxSingle: document.getElementById("setMaxSingle"),
  setMaxDaily: document.getElementById("setMaxDaily"),
  setCreditLimit: document.getElementById("setCreditLimit"),
  setNotifyNotable: document.getElementById("setNotifyNotable"),
  creditDeltaBadge: document.getElementById("creditDeltaBadge"),
  creditSummaryRow: document.getElementById("creditSummaryRow"),
  creditUtilLabel: document.getElementById("creditUtilLabel"),
  creditUtilBar: document.getElementById("creditUtilBar"),
  creditForm: document.getElementById("creditForm"),
  creditScoreInput: document.getElementById("creditScoreInput"),
  creditBureauInput: document.getElementById("creditBureauInput"),
  creditNoteInput: document.getElementById("creditNoteInput"),
  creditHistoryList: document.getElementById("creditHistoryList"),
  accountsList: document.getElementById("accountsList"),
};

function fmtCad(value) {
  const num = Number(value || 0);
  const abs = Math.abs(num).toLocaleString("en-CA", {
    minimumFractionDigits: 2,
    maximumFractionDigits: 2,
  });
  return num < 0 ? `-$${abs}` : `$${abs}`;
}

function showToast(msg) {
  els.toastBar.textContent = msg;
  els.toastBar.classList.remove("hidden");
  clearTimeout(showToast._timer);
  showToast._timer = setTimeout(() => els.toastBar.classList.add("hidden"), 6000);
}

function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = String(text);
  return node;
}

async function apiJson(url, options = {}) {
  const res = await fetch(url, {
    credentials: "same-origin",
    headers: { "Content-Type": "application/json", ...(options.headers || {}) },
    ...options,
  });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    throw new Error(data.detail || `Request failed (${res.status})`);
  }
  return data;
}

async function boot() {
  try {
    const status = await apiJson("/api/v1/finance/auth/status");
    els.authMessage.textContent = "";
    if (!status.initialized) {
      els.dashboardView.classList.add("hidden");
      els.syncNowBtn.classList.add("hidden");
      els.logoutBtn.classList.add("hidden");
      els.authGate.classList.remove("hidden");
      els.loginForm.classList.add("hidden");
      els.verifySetupForm.classList.add("hidden");
      els.setupForm.classList.remove("hidden");
      els.authTitle.textContent = "First-Time Security Setup";
      els.authSubtitle.textContent =
        "Set a master password and pair an authenticator app (2FA) before linking any accounts.";
    } else if (!status.authenticated) {
      els.dashboardView.classList.add("hidden");
      els.syncNowBtn.classList.add("hidden");
      els.logoutBtn.classList.add("hidden");
      els.authGate.classList.remove("hidden");
      els.setupForm.classList.add("hidden");
      els.verifySetupForm.classList.add("hidden");
      els.loginForm.classList.remove("hidden");
      els.authTitle.textContent = "Protected Finance Vault";
      els.authSubtitle.textContent =
        "Enter your master password and 6-digit authenticator code.";
    } else {
      els.authGate.classList.add("hidden");
      els.dashboardView.classList.remove("hidden");
      els.syncNowBtn.classList.remove("hidden");
      els.logoutBtn.classList.remove("hidden");
      await loadDashboard();
    }
  } catch (err) {
    els.authGate.classList.remove("hidden");
    els.authMessage.textContent = err.message;
  }
}

function renderBudgets(budgets) {
  els.budgetList.replaceChildren();
  const visible = budgets.filter((b) => b.monthly_limit > 0 || b.spent > 0);
  if (!visible.length) {
    els.budgetList.appendChild(el("p", "muted", "No budgets configured yet."));
    return;
  }
  for (const b of visible) {
    const row = el("div", "budget-row");
    const top = el("div", "budget-top");
    top.appendChild(el("span", "", b.category.toUpperCase()));
    top.appendChild(
      el("span", "", `${fmtCad(b.spent)} / ${fmtCad(b.monthly_limit)} (${Math.round(b.pct_used)}%)`)
    );
    const track = el("div", "bar-track");
    const fill = el("div", `bar-fill ${b.state === "over" ? "over" : b.state === "warn" ? "warn" : ""}`);
    fill.style.width = `${Math.min(100, Math.max(0, Number(b.pct_used || 0)))}%`;
    track.appendChild(fill);
    row.append(top, track);
    els.budgetList.appendChild(row);
  }
}

function renderAlerts(alerts) {
  els.alertsList.replaceChildren();
  if (!alerts.length) {
    els.alertsList.appendChild(el("p", "muted", "No audit alerts yet."));
    return;
  }
  for (const a of alerts.slice(0, 8)) {
    const item = el("div", `alert-item ${a.severity || "info"}`);
    item.appendChild(el("span", "", a.message));
    item.appendChild(el("span", "muted", `${a.created_at.slice(0, 16).replace("T", " ")} UTC`));
    els.alertsList.appendChild(item);
  }
}

function renderProposals(proposals, tradeEnabled) {
  els.proposalsList.replaceChildren();
  const pending = proposals.filter((p) => p.status === "pending");
  if (!pending.length) {
    els.proposalsList.appendChild(el("p", "muted", "All caught up — no pending proposals."));
    return;
  }
  for (const p of pending) {
    const card = el("div", "proposal-item");
    card.appendChild(el("strong", "", p.title));
    card.appendChild(el("span", "muted", p.summary));
    const actions = el("div", "proposal-actions");
    const approveBtn = el("button", "btn mini primary", tradeEnabled && p.kind === "invest_order" ? "Approve & Execute (2FA)" : "Approve");
    approveBtn.type = "button";
    approveBtn.addEventListener("click", async () => {
      let totpCode = "";
      if (tradeEnabled && p.kind === "invest_order") {
        totpCode = window.prompt("Enter fresh 6-digit 2FA code to execute order:") || "";
        if (!totpCode) return;
      }
      try {
        const res = await apiJson(`/api/v1/finance/proposals/${p.proposal_id}/decide`, {
          method: "POST",
          body: JSON.stringify({ action: "approve", totp_code: totpCode }),
        });
        showToast(res.executed ? `Executed ${p.title}` : res.note || `Approved ${p.title}`);
        await loadDashboard();
      } catch (err) {
        showToast(err.message);
      }
    });
    const dismissBtn = el("button", "btn mini secondary", "Dismiss");
    dismissBtn.type = "button";
    dismissBtn.addEventListener("click", async () => {
      try {
        await apiJson(`/api/v1/finance/proposals/${p.proposal_id}/decide`, {
          method: "POST",
          body: JSON.stringify({ action: "dismiss" }),
        });
        showToast(`Dismissed ${p.title}`);
        await loadDashboard();
      } catch (err) {
        showToast(err.message);
      }
    });
    actions.append(approveBtn, dismissBtn);
    card.appendChild(actions);
    els.proposalsList.appendChild(card);
  }
}

function renderHoldings(holdings, targets) {
  els.holdingsBody.replaceChildren();
  if (!holdings.length) {
    const tr = el("tr");
    const td = el("td", "muted", "No holdings synced yet.");
    td.colSpan = 4;
    tr.appendChild(td);
    els.holdingsBody.appendChild(tr);
  } else {
    for (const h of holdings) {
      const tr = el("tr");
      tr.append(
        el("td", "", h.symbol),
        el("td", "", Number(h.quantity).toFixed(3)),
        el("td", "", fmtCad(h.market_value)),
        el("td", "", h.asset_class)
      );
      els.holdingsBody.appendChild(tr);
    }
  }
  if (targets && targets.length) {
    els.targetInput.value = targets.map((t) => `${t.symbol}:${t.target_pct}`).join(", ");
  }
}

function renderTransactions(txs) {
  els.txBody.replaceChildren();
  if (!txs.length) {
    const tr = el("tr");
    const td = el("td", "muted", "No transactions recorded yet.");
    td.colSpan = 5;
    tr.appendChild(td);
    els.txBody.appendChild(tr);
    return;
  }
  for (const t of txs) {
    const tr = el("tr");
    const amtNode = el("td", `num ${t.amount < 0 ? "neg" : "pos"}`, fmtCad(t.amount));
    tr.append(
      el("td", "", (t.posted_at || "").slice(0, 10)),
      el("td", "", t.merchant),
      el("td", "", t.category),
      el("td", "", t.source),
      amtNode
    );
    els.txBody.appendChild(tr);
  }
}

function renderAccounts(accounts) {
  els.accountsList.replaceChildren();
  if (!accounts.length) {
    els.accountsList.appendChild(el("p", "muted", "No bank or brokerage accounts linked yet."));
    return;
  }
  for (const a of accounts) {
    const row = el("div", "account-item");
    const top = el("div", "budget-top");
    top.append(
      el("strong", "", `${a.institution} — ${a.name}${a.masked_number ? ` (••${a.masked_number})` : ""}`),
      el("span", "", fmtCad(a.balance))
    );
    row.append(top, el("span", "muted", `${a.account_type.toUpperCase()} • ${a.provider}`));
    els.accountsList.appendChild(row);
  }
}

async function loadDashboard() {
  const data = await apiJson("/api/v1/finance/dashboard");
  const s = data.summary;
  els.kpiNetWorth.textContent = fmtCad(s.net_worth);
  els.kpiMonth.textContent = `${s.month} • ${s.timezone}`;
  els.kpiCash.textContent = fmtCad(s.cash_total);
  els.kpiInvestments.textContent = fmtCad(s.investments_total);
  els.kpiSpend.textContent = fmtCad(s.mtd_spend);
  els.kpiEarnings.textContent = `Earned: ${fmtCad(s.total_earnings)}`;
  els.kpiUndeposited.textContent = fmtCad(s.undeposited_cash);
  els.kpiTaxReserve.textContent = fmtCad(s.unmoved_tax_reserve);

  const tradeEnabled = Boolean(data.settings.trade_execution_enabled);
  els.execModeTag.textContent = tradeEnabled ? "2FA Order Exec" : "Read-Only";
  els.modeBadge.textContent = tradeEnabled ? "2FA-Gated Orders" : "Read-Only Guard";

  els.setTaxRate.value = Math.round(data.settings.tax_rate * 100);
  els.setLargePurchase.value = data.settings.large_purchase_alert_cad;
  els.setBankClose.value = data.settings.bank_close_hour;
  els.setBankLead.value = data.settings.bank_reminder_lead_minutes;
  els.setMaxSingle.value = data.settings.max_single_order_cad;
  els.setMaxDaily.value = data.settings.max_daily_order_cad;
  els.setCreditLimit.value = data.settings.total_credit_limit_cad || 0;
  els.setNotifyNotable.checked = data.settings.notify_only_notable !== false;

  const connMap = Object.fromEntries((data.connectors || []).map((c) => [c.provider, c]));
  if (connMap.simplefin) {
    els.simplefinStatus.textContent = connMap.simplefin.last_error
      ? `Last sync issue: ${connMap.simplefin.last_error}`
      : `Connected • Last sync: ${connMap.simplefin.last_sync_at ? connMap.simplefin.last_sync_at.slice(0, 16).replace("T", " ") + " UTC" : "pending"}`;
  }
  if (connMap.wise) {
    els.wiseStatus.textContent = connMap.wise.last_error
      ? `Connected (${connMap.wise.last_error})`
      : `Connected • Last sync: ${connMap.wise.last_sync_at ? connMap.wise.last_sync_at.slice(0, 16).replace("T", " ") + " UTC" : "pending"}`;
  }
  if (!data.snaptrade_configured) {
    els.snaptradeStatus.textContent =
      "Add SNAPTRADE_CLIENT_ID & SNAPTRADE_CONSUMER_KEY on Railway to enable live Wealthsimple Connect.";
  } else if (connMap.snaptrade) {
    els.snaptradeStatus.textContent = connMap.snaptrade.last_error
      ? `Last sync issue: ${connMap.snaptrade.last_error}`
      : `Connected • Last sync: ${connMap.snaptrade.last_sync_at ? connMap.snaptrade.last_sync_at.slice(0, 16).replace("T", " ") + " UTC" : "pending"}`;
  }

  renderBudgets(data.budgets || []);
  renderAlerts(data.alerts || []);
  renderProposals(data.proposals || [], tradeEnabled);
  renderHoldings(data.holdings || [], data.allocation_targets || []);
  renderTransactions(data.transactions || []);
  renderAccounts(data.accounts || []);
  renderCredit(data.credit_summary || {}, data.credit_scores || []);
  runFullAudit(false, true).catch(() => {});
}

function renderCredit(summary, scores) {
  els.creditSummaryRow.replaceChildren();
  const scoreText = summary.latest_score != null ? String(summary.latest_score) : "—";
  const balText = fmtCad(summary.credit_balance || 0);
  const limitText = fmtCad(summary.total_credit_limit_cad || 0);

  if (summary.latest_score == null) {
    els.creditDeltaBadge.textContent = "No score yet";
  } else if (summary.delta != null) {
    els.creditDeltaBadge.textContent = `${summary.delta >= 0 ? "+" : ""}${summary.delta} pts vs last`;
  } else {
    els.creditDeltaBadge.textContent = summary.bureau || "Tracked";
  }

  for (const [label, value] of [
    ["Latest Score", scoreText],
    ["Bureau", summary.bureau || "—"],
    ["Card Balances", balText],
    ["Total Credit Limit", limitText],
  ]) {
    const card = el("article", "kpi-card");
    card.append(el("span", "kpi-label", label), el("strong", "kpi-value", value));
    els.creditSummaryRow.appendChild(card);
  }

  if (summary.utilization_pct != null) {
    els.creditUtilLabel.textContent = `${Number(summary.utilization_pct).toFixed(1)}% (${balText} / ${limitText})`;
    els.creditUtilBar.style.width = `${Math.min(100, Math.max(0, Number(summary.utilization_pct)))}%`;
    els.creditUtilBar.className = `bar-fill ${
      summary.utilization_state === "high"
        ? "over"
        : summary.utilization_state === "warn"
        ? "warn"
        : ""
    }`;
  } else {
    els.creditUtilLabel.textContent = "Set total credit limit below to track utilization %";
    els.creditUtilBar.style.width = "0%";
    els.creditUtilBar.className = "bar-fill";
  }

  els.creditHistoryList.replaceChildren();
  if (!scores.length) {
    els.creditHistoryList.appendChild(
      el("p", "muted", "Log your score here or text `/credit 745` to Naomi.")
    );
    return;
  }
  for (const s of scores.slice(0, 6)) {
    const row = el("div", "alert-item info");
    row.appendChild(
      el(
        "span",
        "",
        `${s.score} (${s.bureau}) — ${(s.recorded_at || "").slice(0, 10)}${s.note ? " • " + s.note : ""}`
      )
    );
    els.creditHistoryList.appendChild(row);
  }
}

function renderFullAudit(audit) {
  els.auditSummaryRow.replaceChildren();
  const stats = [
    ["Avg Monthly Income", fmtCad(audit.avg_monthly_income)],
    ["Avg Monthly Spend", fmtCad(audit.avg_monthly_spend)],
    ["Savings Rate", `${Number(audit.savings_rate_pct || 0).toFixed(1)}%`],
    ["Recurring / Mo", fmtCad(audit.recurring_monthly_total)],
    ["Bank Fees Found", fmtCad(audit.fees_total)],
  ];
  for (const [label, value] of stats) {
    const card = el("article", "kpi-card");
    card.append(el("span", "kpi-label", label), el("strong", "kpi-value", value));
    els.auditSummaryRow.appendChild(card);
  }

  els.categoryBreakdownList.replaceChildren();
  const categories = audit.category_breakdown || [];
  if (!categories.length) {
    els.categoryBreakdownList.appendChild(
      el("p", "muted", "No transactions synced yet — connect BMO or upload a CSV to see every category and merchant.")
    );
  } else {
    for (const c of categories) {
      const details = el("details", "alert-item info");
      const summary = el(
        "summary",
        "",
        `${c.category.toUpperCase()} — ${fmtCad(c.total_spend)} total (${fmtCad(c.avg_monthly_spend)}/mo • ${c.tx_count} tx • ${Number(c.share_pct || 0).toFixed(1)}%)`
      );
      summary.style.cursor = "pointer";
      summary.style.fontWeight = "600";
      details.appendChild(summary);
      for (const m of c.merchants || []) {
        const line = el(
          "div",
          "muted",
          `${m.merchant}: ${fmtCad(m.total_spend)} (${fmtCad(m.avg_monthly_spend)}/mo • ${m.tx_count} tx • ${Number(m.share_of_category_pct || 0).toFixed(0)}%)`
        );
        line.style.paddingLeft = "12px";
        details.appendChild(line);
      }
      els.categoryBreakdownList.appendChild(details);
    }
  }

  els.topMerchantsList.replaceChildren();
  const merchants = audit.top_merchants || [];
  if (!merchants.length) {
    els.topMerchantsList.appendChild(el("p", "muted", "No spending history analyzed yet."));
  } else {
    for (const m of merchants) {
      const row = el("div", "alert-item info");
      row.appendChild(
        el("span", "", `${m.merchant} — ${fmtCad(m.total_spend)} (${m.tx_count} tx)`)
      );
      els.topMerchantsList.appendChild(row);
    }
  }

  els.recurringList.replaceChildren();
  const rec = audit.recurring_charges || [];
  if (!rec.length) {
    els.recurringList.appendChild(el("p", "muted", "No recurring subscriptions detected yet."));
  } else {
    for (const r of rec) {
      const row = el("div", "alert-item warn");
      row.appendChild(
        el(
          "span",
          "",
          `${r.merchant} — ${fmtCad(r.estimated_monthly)}/mo (${r.occurrences} charges)`
        )
      );
      els.recurringList.appendChild(row);
    }
  }
}

async function runFullAudit(applyBudgets = false, silent = false) {
  try {
    if (applyBudgets) {
      const res = await apiJson("/api/v1/finance/budgets/auto-build?days=3650", { method: "POST" });
      renderFullAudit(res.audit);
      showToast(`Applied ${res.applied_budgets.length} recommended monthly budget(s).`);
      await loadDashboard();
    } else {
      const audit = await apiJson("/api/v1/finance/audit/full?days=3650");
      renderFullAudit(audit);
      if (!silent) {
        showToast(`Full audit complete (${audit.tx_count} transactions analyzed).`);
      }
    }
  } catch (err) {
    if (!silent) showToast(err.message);
  }
}

// Event Listeners
els.setupForm.addEventListener("submit", async (e) => {
  e.preventDefault();
  els.authMessage.textContent = "";
  if (els.setupPassword.value !== els.setupPasswordConfirm.value) {
    els.authMessage.textContent = "Passwords do not match.";
    return;
  }
  try {
    const res = await apiJson("/api/v1/finance/auth/setup", {
      method: "POST",
      body: JSON.stringify({ password: els.setupPassword.value }),
    });
    if (res.qr_svg_data_url) {
      els.totpQrImg.src = res.qr_svg_data_url;
      els.totpQrImg.classList.remove("hidden");
    }
    els.totpSecretDisplay.textContent = res.totp_secret;
    els.otpauthLink.href = res.otpauth_uri;
    if (res.ingest_token) {
      els.initialIngestDisplay.textContent = res.ingest_token;
      els.initialIngestBox.classList.remove("hidden");
    }
    els.setupForm.classList.add("hidden");
    els.verifySetupForm.classList.remove("hidden");
    els.verifyTotpInput.focus();
  } catch (err) {
    els.authMessage.textContent = err.message;
  }
});

els.verifySetupForm.addEventListener("submit", async (e) => {
  e.preventDefault();
  els.authMessage.textContent = "";
  try {
    await apiJson("/api/v1/finance/auth/verify-setup", {
      method: "POST",
      body: JSON.stringify({ totp_code: els.verifyTotpInput.value }),
    });
    await boot();
  } catch (err) {
    els.authMessage.textContent = err.message;
  }
});

els.loginForm.addEventListener("submit", async (e) => {
  e.preventDefault();
  els.authMessage.textContent = "";
  try {
    await apiJson("/api/v1/finance/auth/login", {
      method: "POST",
      body: JSON.stringify({
        password: els.loginPassword.value,
        totp_code: els.loginTotp.value,
      }),
    });
    els.loginPassword.value = "";
    els.loginTotp.value = "";
    await boot();
  } catch (err) {
    els.authMessage.textContent = err.message;
  }
});

els.logoutBtn.addEventListener("click", async () => {
  await apiJson("/api/v1/finance/auth/logout", { method: "POST" });
  await boot();
});

els.syncNowBtn.addEventListener("click", async () => {
  els.syncNowBtn.disabled = true;
  try {
    const res = await apiJson("/api/v1/finance/sync", { method: "POST" });
    showToast(
      `Sync done — BMO/SimpleFIN: ${res.simplefin.new_transactions || 0} tx, Wise: ${(res.wise && res.wise.accounts) || 0} accts, Wealthsimple: ${res.snaptrade.holdings || 0} holdings.`
    );
    await loadDashboard();
  } catch (err) {
    showToast(err.message);
  } finally {
    els.syncNowBtn.disabled = false;
  }
});

els.markDepositedBtn.addEventListener("click", async () => {
  const res = await apiJson("/api/v1/finance/earnings/deposit", {
    method: "POST",
    body: JSON.stringify({}),
  });
  showToast(`Marked ${fmtCad(res.amount_marked)} deposited.`);
  await loadDashboard();
});

els.markTaxMovedBtn.addEventListener("click", async () => {
  const res = await apiJson("/api/v1/finance/earnings/tax-moved", {
    method: "POST",
    body: JSON.stringify({}),
  });
  showToast(`Marked ${fmtCad(res.amount_marked)} moved to Tax Savings.`);
  await loadDashboard();
});

els.budgetForm.addEventListener("submit", async (e) => {
  e.preventDefault();
  await apiJson("/api/v1/finance/budgets", {
    method: "PUT",
    body: JSON.stringify({
      category: els.budgetCategory.value.trim(),
      monthly_limit: Number(els.budgetLimit.value),
    }),
  });
  els.budgetCategory.value = "";
  els.budgetLimit.value = "";
  showToast("Budget updated.");
  await loadDashboard();
});

els.autoBuildBudgetsBtn.addEventListener("click", () => runFullAudit(true));
els.runFullAuditBtn.addEventListener("click", () => runFullAudit(false));
els.applyRecommendedBtn.addEventListener("click", () => runFullAudit(true));

els.merchantRuleForm.addEventListener("submit", async (e) => {
  e.preventDefault();
  try {
    const res = await apiJson("/api/v1/finance/categories/rule", {
      method: "PUT",
      body: JSON.stringify({
        pattern: els.rulePattern.value.trim(),
        category: els.ruleCategory.value.trim(),
      }),
    });
    els.rulePattern.value = "";
    els.ruleCategory.value = "";
    showToast(`Saved rule '${res.rule.pattern}' -> ${res.rule.category} (${res.recategorized_count} updated).`);
    await loadDashboard();
    await runFullAudit(false);
  } catch (err) {
    showToast(err.message);
  }
});

els.txForm.addEventListener("submit", async (e) => {
  e.preventDefault();
  const res = await apiJson("/api/v1/finance/transactions", {
    method: "POST",
    body: JSON.stringify({
      kind: els.txKind.value,
      amount: Number(els.txAmount.value),
      merchant: els.txMerchant.value.trim(),
      category: els.txCategory.value.trim(),
    }),
  });
  els.txAmount.value = "";
  els.txMerchant.value = "";
  els.txCategory.value = "";
  showToast((res.alerts && res.alerts[0] && res.alerts[0].message) || "Logged.");
  await loadDashboard();
});

els.targetsForm.addEventListener("submit", async (e) => {
  e.preventDefault();
  const targets = els.targetInput.value
    .split(",")
    .map((part) => part.trim())
    .filter(Boolean)
    .map((pair) => {
      const [symbol, pct] = pair.split(":");
      return { symbol: (symbol || "").trim().toUpperCase(), target_pct: Number(pct || 0) };
    })
    .filter((t) => t.symbol && t.target_pct > 0);
  const res = await apiJson("/api/v1/finance/targets", {
    method: "PUT",
    body: JSON.stringify({ targets }),
  });
  showToast(`Saved ${res.targets.length} target(s); drafted ${res.proposals_created} proposal(s).`);
  await loadDashboard();
});

els.simplefinForm.addEventListener("submit", async (e) => {
  e.preventDefault();
  try {
    await apiJson("/api/v1/finance/connectors/simplefin/connect", {
      method: "POST",
      body: JSON.stringify({ setup_token: els.simplefinToken.value.trim() }),
    });
    els.simplefinToken.value = "";
    showToast("SimpleFIN connected and synced.");
    await loadDashboard();
  } catch (err) {
    showToast(err.message);
  }
});

els.wiseForm.addEventListener("submit", async (e) => {
  e.preventDefault();
  try {
    const res = await apiJson("/api/v1/finance/connectors/wise/connect", {
      method: "POST",
      body: JSON.stringify({ api_token: els.wiseToken.value.trim() }),
    });
    els.wiseToken.value = "";
    const warns = (res.sync && res.sync.warnings) || [];
    showToast(
      warns.length
        ? `Wise connected (${res.sync.accounts} acct(s)). Note: ${warns[0]}`
        : `Wise connected — synced ${res.sync.accounts} acct(s) & ${res.sync.new_transactions} tx.`
    );
    await loadDashboard();
  } catch (err) {
    showToast(err.message);
  }
});

els.connectSnaptradeBtn.addEventListener("click", async () => {
  try {
    const res = await apiJson("/api/v1/finance/connectors/snaptrade/connect", {
      method: "POST",
      body: JSON.stringify({ redirect_uri: window.location.href }),
    });
    if (res.status === "connected" && res.sync) {
      showToast(`Wealthsimple synced — ${res.sync.accounts || 0} account(s), ${res.sync.holdings || 0} holding(s).`);
      await loadDashboard();
    } else if (res.connect_url) {
      window.open(res.connect_url, "_blank", "noopener");
      showToast("Opened Wealthsimple Connect portal in a new tab.");
    }
  } catch (err) {
    showToast(err.message);
  }
});

els.csvForm.addEventListener("submit", async (e) => {
  e.preventDefault();
  const file = els.csvFile.files && els.csvFile.files[0];
  if (!file) return;
  const fd = new FormData();
  fd.append("file", file);
  const res = await fetch("/api/v1/finance/import/csv", {
    method: "POST",
    credentials: "same-origin",
    body: fd,
  });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    showToast(data.detail || "CSV import failed.");
    return;
  }
  els.csvFile.value = "";
  showToast(`Imported ${data.inserted} new row(s) from ${data.parsed_rows} parsed.`);
  await loadDashboard();
});

els.rotateIngestBtn.addEventListener("click", async () => {
  const res = await apiJson("/api/v1/finance/auth/rotate-ingest-token", { method: "POST" });
  els.rotatedTokenBox.textContent = res.ingest_token;
  els.rotatedTokenBox.classList.remove("hidden");
  showToast("New Bearer token generated — copy and save it now.");
});

els.creditForm.addEventListener("submit", async (e) => {
  e.preventDefault();
  try {
    await apiJson("/api/v1/finance/credit-score", {
      method: "POST",
      body: JSON.stringify({
        score: Number(els.creditScoreInput.value),
        bureau: els.creditBureauInput.value,
        note: els.creditNoteInput.value.trim(),
      }),
    });
    els.creditScoreInput.value = "";
    els.creditNoteInput.value = "";
    showToast("Credit score logged.");
    await loadDashboard();
  } catch (err) {
    showToast(err.message);
  }
});

els.settingsForm.addEventListener("submit", async (e) => {
  e.preventDefault();
  await apiJson("/api/v1/finance/settings", {
    method: "PUT",
    body: JSON.stringify({
      tax_rate: Number(els.setTaxRate.value) / 100.0,
      large_purchase_alert_cad: Number(els.setLargePurchase.value),
      bank_close_hour: Number(els.setBankClose.value),
      bank_reminder_lead_minutes: Number(els.setBankLead.value),
      max_single_order_cad: Number(els.setMaxSingle.value),
      max_daily_order_cad: Number(els.setMaxDaily.value),
      total_credit_limit_cad: Number(els.setCreditLimit.value),
      notify_only_notable: Boolean(els.setNotifyNotable.checked),
    }),
  });
  showToast("Auditor rules saved.");
  await loadDashboard();
});

boot();
