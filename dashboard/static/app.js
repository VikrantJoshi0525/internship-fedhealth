const summaryEl = document.getElementById("summary-content");
const alertsTableBody = document.querySelector("#alerts-table tbody");
const roundsTableBody = document.querySelector("#rounds-table tbody");
const roundsHeaderRow = document.querySelector("#rounds-header-row");
const sessionSelector = document.getElementById("session-selector");

let accuracyChart = null;
let macroF1Chart = null;
let selectedSessionId = null;

async function fetchJson(url) {
  const response = await fetch(url);
  if (!response.ok) {
    throw new Error(`Request failed: ${response.status}`);
  }
  return response.json();
}

function formatPercent(value, digits = 2) {
  if (value === null || value === undefined || Number.isNaN(value)) {
    return "-";
  }
  return `${(value * 100).toFixed(digits)}%`;
}

function withSession(url) {
  const full = new URL(url, window.location.origin);
  if (selectedSessionId) {
    full.searchParams.set("session_id", selectedSessionId);
  }
  return full.toString();
}

function renderSummary(summary) {
  summaryEl.innerHTML = "";

  if (!summary.has_data) {
    summaryEl.innerHTML = `
      <p>No completed metrics yet for this run.</p>
      <p class="section-help">Launch training from the new unified workflow and refresh the dashboard.</p>
    `;
    return;
  }

  const items = [
    { label: "Session", value: summary.session_id, help: "Unique training session ID." },
    { label: "Rounds", value: summary.num_rounds, help: "Total completed federated rounds." },
    { label: "Latest Accuracy", value: formatPercent(summary.latest_metrics?.accuracy), help: "Accuracy on the held-out central test set." },
    { label: "Best Macro F1", value: formatPercent(summary.best_macro_f1), help: "Best macro F1 achieved in this session." },
    { label: "Best Round", value: summary.best_round, help: "Round where the best macro F1 was recorded." },
    { label: "Privacy", value: "Local FL only", help: "Raw ECG stays on clients. Only weights are shared." },
  ];

  items.forEach((item) => {
    const div = document.createElement("div");
    div.className = "summary-item";
    div.innerHTML = `
      <div class="summary-item-header">
        <h3>${item.label}</h3>
        <span class="summary-help" title="${item.help}">?</span>
      </div>
      <p>${item.value ?? "-"}</p>
    `;
    summaryEl.appendChild(div);
  });
}

function updateChartData(chart, labels, data, allData) {
  chart.data.labels = labels;
  chart.data.datasets[0].data = data;
  chart.data.datasets[0].allData = allData;
  chart.update();
}

function createCharts() {
  const ctxAcc = document.getElementById("accuracyChart").getContext("2d");
  const ctxF1 = document.getElementById("macroF1Chart").getContext("2d");

  const chartOptions = (title) => ({
    responsive: true,
    maintainAspectRatio: false,
    animation: { duration: 300, easing: "easeInOutQuad" },
    plugins: {
      legend: { display: false },
      title: {
        display: true,
        text: title,
        color: "var(--text-primary)",
        font: { size: 14, weight: "600" },
      },
      tooltip: {
        backgroundColor: "var(--bg-secondary)",
        titleColor: "var(--text-primary)",
        bodyColor: "var(--text-secondary)",
        callbacks: {
          label: (context) => {
            const round = context.chart.data.datasets[0].allData?.[context.dataIndex];
            if (!round) return context.formattedValue;
            const parts = [];
            if (round.accuracy != null) parts.push(`Accuracy: ${formatPercent(round.accuracy)}`);
            if (round.macro_f1 != null) parts.push(`Macro F1: ${formatPercent(round.macro_f1)}`);
            if (round.loss != null) parts.push(`Loss: ${Number(round.loss).toFixed(4)}`);
            return parts;
          },
        },
      },
    },
    scales: {
      x: {
        ticks: { color: "var(--text-muted)" },
        grid: { color: "rgba(55, 65, 81, 0.5)" },
      },
      y: {
        min: 0,
        max: 1,
        ticks: {
          color: "var(--text-muted)",
          callback: (value) => `${value * 100}%`,
        },
        grid: { color: "rgba(55, 65, 81, 0.5)" },
      },
    },
  });

  accuracyChart = new Chart(ctxAcc, {
    type: "line",
    data: {
      labels: [],
      datasets: [
        {
          label: "Accuracy",
          data: [],
          allData: [],
          borderColor: "var(--accent-yellow)",
          backgroundColor: "rgba(250, 204, 21, 0.1)",
          fill: true,
          tension: 0.25,
          pointRadius: 3,
        },
      ],
    },
    options: chartOptions("Model Accuracy"),
  });

  macroF1Chart = new Chart(ctxF1, {
    type: "line",
    data: {
      labels: [],
      datasets: [
        {
          label: "Macro F1",
          data: [],
          allData: [],
          borderColor: "var(--accent-magenta)",
          backgroundColor: "rgba(244, 114, 182, 0.1)",
          fill: true,
          tension: 0.25,
          pointRadius: 3,
        },
      ],
    },
    options: chartOptions("Macro F1"),
  });
}

function renderCharts(rounds) {
  if (!accuracyChart || !macroF1Chart) return;
  const labels = rounds.map((row) => `Round ${row.round}`);
  updateChartData(accuracyChart, labels, rounds.map((row) => row.accuracy ?? null), rounds);
  updateChartData(macroF1Chart, labels, rounds.map((row) => row.macro_f1 ?? null), rounds);
}

function renderRoundsTable(rounds, summary) {
  roundsHeaderRow.innerHTML = "";
  roundsTableBody.innerHTML = "";

  if (!rounds.length) {
    const tr = document.createElement("tr");
    tr.innerHTML = '<td colspan="4">No rounds logged for this session.</td>';
    roundsTableBody.appendChild(tr);
    return;
  }

  const keys = Object.keys(rounds[0]).filter((key) => key !== "timestamp" && key !== "round");
  ["Round", "Timestamp", ...keys].forEach((label) => {
    const th = document.createElement("th");
    th.textContent = label;
    roundsHeaderRow.appendChild(th);
  });

  rounds.slice().reverse().forEach((row) => {
    const tr = document.createElement("tr");
    if (summary.best_round === row.round) {
      tr.classList.add("best-round-row");
    }

    const values = [row.round, row.timestamp, ...keys.map((key) => row[key])];
    values.forEach((value, index) => {
      const td = document.createElement("td");
      if (index >= 2 && /accuracy|acc|f1/i.test(keys[index - 2])) {
        td.textContent = formatPercent(value);
      } else if (typeof value === "number") {
        td.textContent = Number.isInteger(value) ? value : value.toFixed(4);
      } else {
        td.textContent = value ?? "-";
      }
      tr.appendChild(td);
    });
    roundsTableBody.appendChild(tr);
  });
}

function renderAlerts(data) {
  alertsTableBody.innerHTML = "";
  if (!data.alerts?.length) {
    const tr = document.createElement("tr");
    tr.innerHTML = '<td colspan="5">No alerts for this session yet.</td>';
    alertsTableBody.appendChild(tr);
    return;
  }

  data.alerts.slice().reverse().forEach((alert) => {
    const tr = document.createElement("tr");
    tr.innerHTML = `
      <td>${alert.timestamp ?? "-"}</td>
      <td>${alert.patient_id ?? "-"}</td>
      <td>${alert.class_name ?? "-"}</td>
      <td><span class="badge ${alert.severity ?? "info"}">${alert.severity ?? "info"}</span></td>
      <td>${alert.message ?? "-"}</td>
    `;
    alertsTableBody.appendChild(tr);
  });
}

async function loadSessions() {
  const data = await fetchJson("/api/sessions");
  sessionSelector.innerHTML = "";

  if (!data.sessions?.length) {
    const option = document.createElement("option");
    option.textContent = "No sessions found";
    sessionSelector.appendChild(option);
    selectedSessionId = null;
    return;
  }

  data.sessions.forEach((session) => {
    const option = document.createElement("option");
    option.value = session.id;
    option.textContent = `${session.id} (${session.status})`;
    sessionSelector.appendChild(option);
  });

  if (!selectedSessionId || !data.sessions.some((session) => session.id === selectedSessionId)) {
    selectedSessionId = data.sessions[0].id;
  }
  sessionSelector.value = selectedSessionId;
}

async function refresh() {
  try {
    await loadSessions();
    const [summary, roundsData, alertsData] = await Promise.all([
      fetchJson(withSession("/api/summary")),
      fetchJson(withSession("/api/rounds?limit=100")),
      fetchJson(withSession("/api/alerts?limit=50")),
    ]);

    renderSummary(summary);
    renderCharts(roundsData.rounds ?? []);
    renderRoundsTable(roundsData.rounds ?? [], summary);
    renderAlerts(alertsData);
  } catch (error) {
    console.error(error);
    summaryEl.innerHTML = '<p style="color:#fca5a5;">Failed to load monitoring data.</p>';
  }
}

sessionSelector.addEventListener("change", async (event) => {
  selectedSessionId = event.target.value;
  await refresh();
});

createCharts();
refresh();
setInterval(refresh, 5000);
