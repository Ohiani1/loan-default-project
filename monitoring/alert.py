"""Turn a report into a GitHub issue, which emails everyone watching the repository.

Run: python -m monitoring.alert reports [--drill NAME] [--dry-run]

  alert              open an issue, or update the one that is open
  ok                 close the open issue, with a comment
  not enough data    change nothing: silence is neither a problem nor a recovery

Needs GITHUB_TOKEN with permission to write issues, and GITHUB_REPOSITORY.
"""

import argparse
import json
import os
import urllib.request
from pathlib import Path

LABEL, DRILL_LABEL = "drift-alert", "drift-drill"
NEXT_STEPS = """
### What to do

1. Look for a broken caller first. A jump in one feature, or many refused requests, is more often a bug than a new kind of borrower.
2. If the change is real, check the declined share, and whether newer loans with known outcomes exist.
3. Only with new labelled data, add it to `data/manifest.yaml` and run the [Retrain workflow]({retrain}). [Why retraining is not automatic]({why}).

This issue is updated by each run and closes itself when a run finds nothing.
"""  # noqa: E501


def github(method: str, path: str, body: dict | None = None):
    base = os.environ.get("GITHUB_API_URL", "https://api.github.com")
    request = urllib.request.Request(
        f"{base}/repos/{os.environ['GITHUB_REPOSITORY']}/{path}",
        json.dumps(body).encode() if body is not None else None,
        {
            "accept": "application/vnd.github+json",
            "authorization": f"Bearer {os.environ['GITHUB_TOKEN']}",
            "content-type": "application/json",
        },
        method=method,
    )
    with urllib.request.urlopen(request, timeout=30) as response:
        return json.load(response)


def compose(report: dict, table: str, drill: str | None) -> dict:
    """The issue's title, body and label."""
    repo = f"https://github.com/{os.environ.get('GITHUB_REPOSITORY', 'OWNER/REPO')}"
    drifted = [f for f, d in report["drift"]["features"].items() if d["level"] == "alert"]
    title = f"Drift in {', '.join(drifted)}" if drifted else "Data quality problem in live requests"
    body = table + NEXT_STEPS.format(
        retrain=f"{repo}/actions/workflows/retrain.yml",
        why=f"{repo}/blob/main/docs/monitoring.md#retraining",
    )
    if drill:
        title = f"[Drill] {title}"
        body = f"> This is a drill, `{drill}`: the traffic was made up to test the alert.\n\n{body}"
    if "GITHUB_RUN_ID" in os.environ:
        body += f"\n[The run that found this]({repo}/actions/runs/{os.environ['GITHUB_RUN_ID']})\n"
    return {"title": title, "body": body, "labels": [DRILL_LABEL if drill else LABEL]}


def notify(report: dict, table: str, drill: str | None = None) -> str:
    """Bring the issue in line with the report, and say what was done."""
    issue = compose(report, table, drill)
    # Drills have their own label, so one can never update or close a real alert.
    # The list also holds pull requests, which anyone may have labelled.
    found = github("GET", f"issues?state=open&labels={issue['labels'][0]}")
    current = next((i for i in found if "pull_request" not in i), None)
    if report["status"] == "alert":
        if current:
            github("PATCH", f"issues/{current['number']}", issue)
            return f"Updated {current['html_url']}"
        owner = os.environ["GITHUB_REPOSITORY"].split("/")[0]
        return f"Opened {github('POST', 'issues', {**issue, 'assignees': [owner]})['html_url']}"
    if report["status"] == "ok" and current:
        path = f"issues/{current['number']}"
        github("POST", f"{path}/comments", {"body": f"Back within the limits.\n\n{table}"})
        github("PATCH", path, {"state": "closed", "state_reason": "completed"})
        return f"Closed {current['html_url']}"
    return "Nothing to report"


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("folder", type=Path, help="where monitoring.report wrote its files")
    ap.add_argument("--drill", help="name of the simulated scenario, if the traffic is made up")
    ap.add_argument("--dry-run", action="store_true", help="print the issue instead")
    args = ap.parse_args()
    result = json.loads((args.folder / "report.json").read_text())
    markdown = (args.folder / "report.md").read_text()
    if args.dry_run:
        issue = compose(result, markdown, args.drill)
        print(f"{issue['title']}\n\n{issue['body']}" if result["status"] == "alert" else "No alert")
    else:
        print(notify(result, markdown, args.drill))
