// Load test for POST /predict, one loan per request.
//
//   k6 run tests/load/predict.js                            climb until the API can't keep up
//   k6 run -e RATE=10,20 tests/load/predict.js              only these requests per second
//
// Options: -e URL=http://localhost:8000  -e API_KEY=...  -e DURATION=30s
// Requests arrive on a schedule, whether or not earlier ones were answered, as real ones do.
// Use a local copy: these made-up loans would show up as drift in the live prediction log.
import http from "k6/http";
import { check } from "k6";

const URL = __ENV.URL || "http://localhost:8000";
const RATES = __ENV.RATE ? __ENV.RATE.split(",").map(Number) : [25, 50, 100, 150, 200, 250, 300];
const DURATION = __ENV.DURATION || "15s";
const seconds = parseInt(DURATION);

const scenarios = {};
const thresholds = {};
RATES.forEach((rate, i) => {
  const name = `rate_${String(rate).padStart(4, "0")}`;
  scenarios[name] = {
    executor: "constant-arrival-rate",
    rate,
    duration: DURATION,
    startTime: `${i * (seconds + 3)}s`,
    preAllocatedVUs: 100,
    maxVUs: 100,
    gracefulStop: "3s",
  };
  // k6 only reports a scenario's own numbers if it has a threshold, so these always pass.
  thresholds[`http_req_duration{scenario:${name}}`] = ["max>=0"];
  thresholds[`http_reqs{scenario:${name}}`] = ["count>=0"];
  thresholds[`checks{scenario:${name}}`] = ["rate>=0"];
});

export const options = {
  scenarios,
  thresholds,
  summaryTrendStats: ["p(50)", "p(95)", "p(99)", "max"],
};

const pick = (list) => list[Math.floor(Math.random() * list.length)];

export default function () {
  const loan = {
    revenue: 30000 + Math.floor(Math.random() * 90000),
    dti_n: Math.round(Math.random() * 3500) / 100,
    loan_amnt: 1000 + 25 * Math.floor(Math.random() * 1000),
    fico_n: 662 + 5 * Math.floor(Math.random() * 25),
    emp_length: pick(["< 1 year", "2 years", "5 years", "10+ years"]),
    purpose: pick(["credit_card", "debt_consolidation", "home_improvement"]),
    home_ownership_n: pick(["MORTGAGE", "OWN", "RENT"]),
    addr_state: pick(["CA", "NY", "TX", "FL", "IL"]),
  };
  const headers = { "content-type": "application/json" };
  if (__ENV.API_KEY) headers["x-api-key"] = __ENV.API_KEY;
  const answer = http.post(`${URL}/predict`, JSON.stringify(loan), { headers });
  check(answer, { "status is 200": (r) => r.status === 200 });
}

export function handleSummary(data) {
  const lines = ["| Asked for, per second | Answered, per second | p50 | p95 | p99 | Failed |"];
  lines.push("|---|---|---|---|---|---|");
  RATES.forEach((rate) => {
    const tag = `{scenario:rate_${String(rate).padStart(4, "0")}}`;
    const time = data.metrics[`http_req_duration${tag}`].values;
    const count = data.metrics[`http_reqs${tag}`].values.count;
    const failed = 1 - data.metrics[`checks${tag}`].values.rate;
    const ms = (p) => `${time[p].toFixed(time[p] < 100 ? 1 : 0)} ms`;
    lines.push(
      `| ${rate} | ${(count / seconds).toFixed(1)} | ${ms("p(50)")} | ${ms("p(95)")} | ` +
        `${ms("p(99)")} | ${(failed * 100).toFixed(1)}% |`,
    );
  });
  return { stdout: lines.join("\n") + "\n" };
}
