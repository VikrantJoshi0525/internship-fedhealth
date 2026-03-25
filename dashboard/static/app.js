const summaryEl = document.getElementById("summary-content");
const alertsTableBody = document.querySelector("#alerts-table tbody");
const roundsTableBody = document.querySelector("#rounds-table tbody");
const roundsHeaderRow = document.querySelector("#rounds-header-row");

let accuracyChart = null;
let macroF1Chart = null;
let lastRenderedRounds = 0;

async function fetchJson(url) {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`Request failed: ${res.status}`);
  return res.json();
}

function formatPercent(x, digits = 2) {
  if (x === null || x === undefined) return "–";
  return (x * 100).toFixed(digits) + "%";
}

function renderSummary(summary) {
  summaryEl.innerHTML = "";

  if (!summary.has_data) {
    summaryEl.innerHTML = "<p>No training metrics yet. Run the FL server first.</p>";
    return;
  }

  const items = [
    {
      label: "Training Rounds",
      value: summary.num_rounds,
      icon: "🔄",
      help: "The total number of federated training rounds completed.",
    },
    {
      label: "Latest Accuracy",
      value: formatPercent(summary.latest_metrics?.accuracy ?? null),
      icon: "🎯",
      help: "The model's accuracy on the central test set after the last round.",
    },
    {
      label: "Peak Performance",
      value: formatPercent(summary.best_macro_f1 ?? null),
      icon: "🏆",
      help: "The highest Macro F1-Score achieved so far. This score measures the model's quality across all arrhythmia classes.",
    },
    {
      label: "Best Round",
      value: summary.best_round,
      icon: "⭐",
      help: "The training round where the model achieved its peak performance.",
    },
  ];

  items.forEach((item) => {
    const div = document.createElement("div");
    div.className = "summary-item";
    div.innerHTML = `
      <div class="summary-item-header">
        <h3>${item.label}</h3>
        <span class="summary-help" title="${item.help}">?</span>
      </div>
      <p><span class="summary-icon">${item.icon}</span> ${item.value}</p>
    `;
    summaryEl.appendChild(div);
  });
}

function updateChartData(chart, labels, data) {
  chart.data.labels = labels;
  chart.data.datasets[0].data = data;
  chart.update();
}

function createCharts() {
  const ctxAcc = document.getElementById("accuracyChart").getContext("2d");
  const ctxF1 = document.getElementById("macroF1Chart").getContext("2d");

  const chartOptions = (title) => ({
    responsive: true,
    maintainAspectRatio: false,
    animation: {
      duration: 400,
      easing: "easeInOutQuad",
    },
    plugins: {
      legend: { display: false },
      title: {
        display: true,
        text: title,
        color: "var(--text-primary)",
        font: { size: 14, weight: "600" },
        padding: { bottom: 15 },
      },
      tooltip: {
        backgroundColor: "var(--bg-secondary)",
        titleColor: "var(--text-primary)",
        bodyColor: "var(--text-secondary)",
        boxPadding: 5,
        callbacks: {
          label: (ctx) => {
            const r = ctx.chart.data.datasets[0].allData[ctx.dataIndex];
            const accVal = r.accuracy;
            const macro = r.macro_f1;
            const loss = r.loss;
            const parts = [];
            if (accVal != null) parts.push(`Accuracy: ${formatPercent(accVal)}`);
            if (macro != null) parts.push(`Macro F1: ${formatPercent(macro)}`);
            if (loss != null) parts.push(`Loss: ${loss.toFixed(4)}`);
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
        ticks: { color: "var(--text-muted)", callback: (v) => `${v * 100}%` },
        grid: { color: "rgba(55, 65, 81, 0.5)" },
        min: 0,
        max: 1,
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
          tension: 0.3,
          pointRadius: 3,
          pointHoverRadius: 6,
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
          tension: 0.3,
          pointRadius: 3,
          pointHoverRadius: 6,
        },
      ],
    },
    options: chartOptions("Model F1-Score (Quality)"),
  });
}

function renderCharts(rounds) {
  if (!accuracyChart || !macroF1Chart) {
    // This should not happen if createCharts is called first, but as a fallback.
    return;
  }

  const labels = rounds.map((r) => `Round ${r.round}`);
  const acc = rounds.map((r) => r.accuracy ?? null);
  const macroF1 = rounds.map((r) => r.macro_f1 ?? null);

  // Pass the full round data to the tooltip callback
  accuracyChart.data.datasets[0].allData = rounds;
  macroF1Chart.data.datasets[0].allData = rounds;

  updateChartData(accuracyChart, labels, acc);
  updateChartData(macroF1Chart, labels, macroF1);
}

function renderRoundsTable(rounds, summary) {
  roundsTableBody.innerHTML = "";
  roundsHeaderRow.innerHTML = "";

  if (!rounds || rounds.length === 0) {
    const tr = document.createElement("tr");
    tr.innerHTML = '<td colspan="4">No rounds logged yet. Start training to see metrics.</td>';
    roundsTableBody.appendChild(tr);
    return;
  }

  const sample = rounds[0];
  const metricKeys = Object.keys(sample).filter((k) => k !== "timestamp" && k !== "round");

  const thRound = document.createElement("th");
  thRound.textContent = "Round";
  roundsHeaderRow.appendChild(thRound);

  const thTime = document.createElement("th");
  thTime.textContent = "Timestamp";
  roundsHeaderRow.appendChild(thTime);

  metricKeys.forEach((key) => {
    const th = document.createElement("th");
    th.textContent = key;
    roundsHeaderRow.appendChild(th);
  });

  const ordered = rounds.slice().reverse();
  ordered.forEach((r) => {
    const tr = document.createElement("tr");
    if (summary.has_data && r.round === summary.best_round) {
      tr.classList.add("best-round-row");
      tr.title = "This is the best performing round so far.";
    }

    const tdRound = document.createElement("td");
    tdRound.textContent = r.round;
    tr.appendChild(tdRound);

    const tdTime = document.createElement("td");
    tdTime.textContent = r.timestamp || "";
    tr.appendChild(tdTime);

    metricKeys.forEach((key) => {
      const td = document.createElement("td");
      const val = r[key];
      if (val === null || val === undefined || Number.isNaN(val)) {
        td.textContent = "–";
      } else if (/accuracy|acc|f1/i.test(key)) {
        td.textContent = formatPercent(val);
      } else {
        td.textContent = typeof val === "number" ? val.toFixed(4) : String(val);
      }
      tr.appendChild(td);
    });

    roundsTableBody.appendChild(tr);
  });
}

function renderAlerts(data) {
  alertsTableBody.innerHTML = "";
  if (!data.alerts || data.alerts.length === 0) {
    const tr = document.createElement("tr");
    tr.innerHTML = '<td colspan="5">No alerts yet.</td>';
    alertsTableBody.appendChild(tr);
    return;
  }

  data.alerts
    .slice()
    .reverse()
    .forEach((alert) => {
      const tr = document.createElement("tr");
      const ts = alert.timestamp || "";
      const patient = alert.patient_id || "–";
      const cls = alert.class_name || "";
      const sev = alert.severity || "info";
      const msg = alert.message || "";

      tr.innerHTML = `
        <td>${ts}</td>
        <td>${patient}</td>
        <td>${cls}</td>
        <td><span class="badge ${sev}">${sev}</span></td>
        <td>${msg}</td>
      `;
      alertsTableBody.appendChild(tr);
    });
}

async function refresh() {
  try {
    const [summary, roundsData, alerts] = await Promise.all([
      fetchJson("/api/summary"),
      fetchJson("/api/rounds?limit=100"),
      fetchJson("/api/alerts?limit=50"),
    ]);

    renderSummary(summary);
    if (roundsData.rounds && roundsData.rounds.length > 0) {
      renderCharts(roundsData.rounds);
      renderRoundsTable(roundsData.rounds, summary);
    }
    renderAlerts(alerts);
  } catch (err) {
    console.error(err);
    summaryEl.innerHTML = `<p style="color:#fca5a5;">Failed to load data from monitoring server.</p>`;
  }
}

// Initialize charts once on script load
createCharts();
refresh();
setInterval(refresh, 5000);
