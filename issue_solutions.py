"""Extract attributable evidence from the merged PR that closed an Issue."""

import re
import uuid
from datetime import datetime
from urllib.parse import urlsplit

from github_issues import github_request

SOLUTIONS = "github_issue_solutions"
RESOLVED = "github_issues_resolved"


def available_timestamp(*dates):
    """Without every contributing version date the chunk is ineligible for historical retrieval."""
    if not all(dates):
        return None
    return max(datetime.fromisoformat(value).timestamp() for value in dates)


def solution_id(issue_url, pr_url, section="Fix summary", index=0):
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"{issue_url}|{pr_url}|{section}|{index}"))


def rest_pages(session, endpoint):
    url = endpoint
    seen = set()
    while url:
        if urlsplit(url).netloc != "api.github.com" or urlsplit(url).scheme != "https" or url in seen:
            raise RuntimeError("Invalid GitHub pagination link")
        seen.add(url)
        params = {"per_page": 100} if url == endpoint else None
        response = github_request(lambda: session.get(url, params=params, timeout=(10, 90)))
        rows = response.json()
        if not isinstance(rows, list):
            raise ValueError(f"Expected a list from {endpoint}")
        yield from rows
        url = response.links.get("next", {}).get("url")


def labeled_statement(body, labels):
    lines = [line.strip() for line in body.splitlines() if line.strip()]
    for i, line in enumerate(lines):
        label = line.lstrip("# ").replace("**", "").strip()
        match = re.fullmatch(rf"(?:{labels})\s*(?:[:—-]\s*(.*))?", label, re.I)
        if match:
            if match[1]:
                return match[1]
            if i + 1 < len(lines) and not lines[i + 1].startswith("#"):
                return lines[i + 1]
    return ""


def reported_reason(body):
    explicit = labeled_statement(body, "root cause|cause|why|причина")
    if explicit:
        return explicit
    return next((line.strip() for line in body.splitlines()
                 if re.search(r"\b(because|caused by|due to|из-за)\b", line, re.I)),
                "Not stated explicitly in the PR description.")


def change_description(body, fallback):
    """Prefer the author's change summary to boilerplate or issue references."""
    explicit = labeled_statement(body, "solution|fix|changes|implementation|решение|изменения")
    if explicit:
        return explicit[:600]
    for paragraph in re.split(r"\n\s*\n", body):
        lines = [line.strip(" \t-*") for line in paragraph.splitlines()
                 if not line.lstrip().startswith(("#", "- [", "```"))]
        for line in lines:
            if re.search(r"\b(add(?:s|ed)?|replac(?:e|es|ed)|skip(?:s|ped)?|avoid(?:s|ed)?|"
                         r"handl(?:e|es|ed)|remov(?:e|es|ed)|validat(?:e|es|ed)|"
                         r"preserv(?:e|es|ed)|исправлен\w*|добав\w+|замен\w+)\b", line, re.I):
                return line[:600]
    return fallback


def solution_sections(session, issue, pr_url, *, include_discussion=True):
    match = re.fullmatch(r"https://github\.com/([\w.-]+)/([\w.-]+)/pull/(\d+)", pr_url, re.ASCII)
    if not match:
        raise ValueError("Invalid closing pull request URL")
    owner, repo, number = match.groups()
    base = f"https://api.github.com/repos/{owner}/{repo}"
    endpoint = f"{base}/pulls/{number}"
    pr = github_request(lambda: session.get(endpoint, timeout=(10, 90))).json()
    if not pr["merged"] or pr["base"]["repo"]["private"]:
        return
    sha = pr["merge_commit_sha"]
    if not sha:
        raise ValueError(f"Missing merge commit SHA for {pr_url}")
    meta = dict(issue_number=issue["number"], issue_url=issue["url"], pr_number=int(number),
                pr_url=pr_url, commit_sha=sha, source=pr_url, title=issue["title"],
                merged_at=pr.get("merged_at"), pr_created_at=pr.get("created_at"))
    dates = (issue.get("updatedAt"), issue.get("closedAt"), pr.get("updated_at"), pr.get("merged_at"))
    meta["available_ts"] = available_timestamp(*dates)
    files = list(rest_pages(session, endpoint + "/files"))
    body = re.sub(r"<!--.*?(?:-->|\Z)", "", pr["body"] or "", flags=re.S).strip()
    changes = ", ".join(f"{f['filename']} (+{f['additions']}/-{f['deletions']})" for f in files[:5])
    summary = (f"Merged change: {pr['title']}\nReported cause: {reported_reason(body)[:600]}\n"
               f"Author's fix description: {change_description(body, pr['title'])}\n"
               f"Changed files ({pr['changed_files']} total): {changes or 'none listed'}")
    # Keep a concrete implementation excerpt with the paired Issue even when
    # the PR body is empty and the separately indexed diff ranks far below it.
    for f in files:
        changed_lines = [line for line in (f.get("patch") or "").splitlines()
                         if line.startswith(("+", "-")) and line[1:].strip()]
        if changed_lines:
            excerpt = "\n".join(line[:160] for line in changed_lines[:4])
            summary += f"\nMerged diff excerpt ({f['filename']}):\n{excerpt}"
            break
    if len(files) < pr["changed_files"] or any(not f.get("patch") for f in files):
        summary += "\nGitHub supplied only partial patch coverage."
    yield meta, "Fix summary", "merged_fix", pr_url, summary
    if body:
        yield meta, "PR description", "pr_description", pr_url, body
    for f in files:
        if f.get("patch"):
            patch = f"~~~diff\n{f['patch']}\n~~~"
            yield meta, f"Diff: {f['filename']}", "merged_diff", pr_url + "/files", patch
    if not include_discussion:
        return
    for path, label in [(f"{base}/issues/{number}/comments", "Conversation"),
                        (endpoint + "/comments", "Review comment"), (endpoint + "/reviews", "Review")]:
        for comment in rest_pages(session, path):
            if (comment["body"] or "").strip():
                dated = dict(meta, available_ts=available_timestamp(*dates, comment.get("updated_at")))
                yield (dated, f"{label} {comment['id']}", "discussion", comment.get("html_url") or pr_url,
                       comment["body"].strip())
