"""Read public GitHub Issues and their closing events, without loading comments."""

import logging
import re
import time
from urllib.parse import urlsplit

import requests


ISSUES_QUERY = """
query($owner:String!, $name:String!, $cursor:String, $evaluation:Boolean!, $direction:OrderDirection!) {
  repository(owner:$owner, name:$name) {
    nameWithOwner isPrivate
    issues(first:50, after:$cursor, states:[CLOSED],
           orderBy:{field:CREATED_AT,direction:$direction}) {
      pageInfo { hasNextPage endCursor }
      nodes {
        id number title body url createdAt updatedAt closedAt
        lastEditedAt @include(if:$evaluation)
        firstRename: timelineItems(first:1, itemTypes:[RENAMED_TITLE_EVENT]) @include(if:$evaluation) {
          nodes { ... on RenamedTitleEvent { previousTitle } }
        }
        timelineItems(last:1, itemTypes:[CLOSED_EVENT]) {
          nodes { ... on ClosedEvent { closer {
            __typename
            ... on PullRequest { merged url }
            ... on Commit { id oid }
          } } }
        }
      }
    }
  }
}
"""

COMMIT_QUERY = """
query($id:ID!, $cursor:String) {
  node(id:$id) { ... on Commit {
    associatedPullRequests(first:100, after:$cursor) {
      nodes { merged url mergeCommit { oid } }
      pageInfo { hasNextPage endCursor }
    }
  } }
}
"""


def repository_name(url):
    parts = urlsplit(url)
    path = parts.path.rstrip("/").removesuffix(".git")
    if (parts.scheme != "https" or parts.netloc.lower() != "github.com"
            or parts.query or parts.fragment
            or not re.fullmatch(r"/[\w.-]+/[\w.-]+", path, re.ASCII)
            or any(part in {".", ".."} for part in path.split("/"))):
        raise ValueError("Expected https://github.com/OWNER/REPOSITORY")
    return path[1:]


def github_request(send, *, graph=False):
    for attempt in range(6):
        try:
            response = send()
        except (requests.Timeout, requests.ConnectionError):
            if attempt == 5:
                raise
            time.sleep(2 ** attempt)
            continue
        errors = response.json().get("errors", []) if graph and response.ok else []
        limited = (response.status_code == 429
                   or response.status_code == 403 and (
                       "retry-after" in response.headers
                       or response.headers.get("X-RateLimit-Remaining") == "0"
                       or "rate limit" in response.text.lower())
                   or any(e.get("type") == "RATE_LIMITED"
                          or "rate limit" in e.get("message", "").lower() for e in errors))
        if not limited and response.status_code not in {500, 502, 503, 504}:
            response.raise_for_status()
            if errors:
                raise RuntimeError(f"GitHub GraphQL: {errors}")
            return response
        if attempt == 5:
            raise RuntimeError(f"GitHub retry limit reached (HTTP {response.status_code})")
        delay = 2 ** attempt
        if limited:
            delay = max(delay, float(response.headers.get("Retry-After", 60 * delay)))
            if response.headers.get("X-RateLimit-Remaining") == "0":
                delay = max(delay, float(response.headers.get("X-RateLimit-Reset", 0)) - time.time() + 1)
        logging.warning("GitHub API busy or rate limited, retrying in %.0fs", delay)
        time.sleep(delay)


def graphql(session, query, variables):
    response = github_request(lambda: session.post("https://api.github.com/graphql",
                              json={"query": query, "variables": variables}, timeout=(10, 90)), graph=True)
    return response.json()["data"]


def next_cursor(connection, previous):
    page = connection["pageInfo"]
    if page["hasNextPage"]:
        cursor = page["endCursor"]
        if not cursor or cursor == previous:
            raise RuntimeError("GitHub returned an invalid pagination cursor")
        return cursor
    return None


def closing_pr(session, issue):
    events = issue["timelineItems"]["nodes"]
    closer = events[-1]["closer"] if events else None
    if not closer:
        return None
    if closer["__typename"] == "PullRequest":
        return closer["url"] if closer["merged"] else None
    if closer["__typename"] == "Commit":
        cursor = None
        while True:
            node = graphql(session, COMMIT_QUERY, {"id": closer["id"], "cursor": cursor})["node"]
            if not node:
                return None
            connection = node["associatedPullRequests"]
            for pr in connection["nodes"]:
                if pr["merged"] and (pr["mergeCommit"] or {}).get("oid") == closer["oid"]:
                    return pr["url"]
            cursor = next_cursor(connection, cursor)
            if not cursor:
                break
    return None


def issue_pages(session, repository, *, evaluation=False):
    owner, name = repository.split("/")
    cursor = None
    while True:
        data = graphql(session, ISSUES_QUERY, {"owner": owner, "name": name, "cursor": cursor,
                       "evaluation": evaluation, "direction": "DESC" if evaluation else "ASC"})
        repo = data["repository"]
        if not repo or repo["isPrivate"]:
            raise ValueError("A public GitHub repository is required")
        connection = repo["issues"]
        yield repo["nameWithOwner"], connection["nodes"]
        cursor = next_cursor(connection, cursor)
        if not cursor:
            break
