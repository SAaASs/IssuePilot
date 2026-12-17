"""Classify GitHub Issues with the locally fine-tuned XLM-RoBERTa checkpoint.

    python issue_classifier.py --text "Please support exporting JSON"
    python issue_classifier.py --issue-url https://github.com/OWNER/REPO/issues/123
    python issue_classifier.py --repository https://github.com/OWNER/REPO --limit 50 --batch-size 8
    python rag_pipeline.py --issue-text "IndexError while reading an empty row" --json

Repository mode emits one JSON object per Issue. Confidence is the highest
softmax probability. Use --checkpoint or ISSUEPILOT_CLASSIFIER_PATH to select
another locally exported fine-tuned checkpoint.
"""

import argparse
import json
import logging
import os
import sys
from itertools import islice
from pathlib import Path

import requests

from github_issues import repository_name
from issue_solutions import rest_pages

DEFAULT_CHECKPOINT = Path(__file__).resolve().with_name("issuepilot_xlmr")
LABELS = {"bug", "feature", "question"}
LOG = logging.getLogger(__name__)


def issue_text(title, body):
    # test.ipynb trains on text; the lowercase text_norm column is for deduplication only.
    text = f"{title or ''} {body or ''}".strip()
    if not text:
        raise ValueError("У Issue должен быть заголовок или описание")
    return text


class IssueClassifier:
    def __init__(self, checkpoint=None, device=None):
        path = Path(checkpoint or os.getenv("ISSUEPILOT_CLASSIFIER_PATH") or DEFAULT_CHECKPOINT)
        for filename in ("config.json", "model.safetensors", "tokenizer.json"):
            if not (path / filename).is_file():
                raise FileNotFoundError(f"Отсутствует {path / filename}. Поместите обученный checkpoint в "
                                        f"{DEFAULT_CHECKPOINT} или укажите --checkpoint.")
        import torch
        from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer

        config = AutoConfig.from_pretrained(path, local_files_only=True)
        self.labels = [config.id2label.get(i) for i in range(config.num_labels)]
        if (config.model_type != "xlm-roberta" or config.num_labels != 3 or set(self.labels) != LABELS
                or "XLMRobertaForSequenceClassification" not in (config.architectures or [])):
            raise ValueError(f"В {path} ожидается XLM-RoBERTa с обученной головой bug/feature/question")
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        LOG.info("Загрузка классификатора из %s на %s", path, self.device)
        self.tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
        self.model, info = AutoModelForSequenceClassification.from_pretrained(
            path, config=config, local_files_only=True, use_safetensors=True, output_loading_info=True)
        if any(info.get(k) for k in ("missing_keys", "mismatched_keys", "error_msgs")):
            raise ValueError(f"Неполные или несовместимые веса в {path}: {info}")
        self.model.to(self.device).eval()

    def predict_batch(self, issues, batch_size=8):
        """Return one prediction per {title, body} record, preserving input order."""
        import torch
        if batch_size < 1:
            raise ValueError("batch_size должен быть положительным")
        iterator = iter(issues)
        predictions = []
        with torch.inference_mode():
            while batch := list(islice(iterator, batch_size)):
                texts = [issue_text(row.get("title"), row.get("body")) for row in batch]
                tokens = self.tokenizer(texts, truncation=True, max_length=256, padding=True,
                                        pad_to_multiple_of=8, return_tensors="pt").to(self.device)
                probabilities = self.model(**tokens).logits.float().softmax(dim=-1).cpu()
                if not torch.isfinite(probabilities).all():
                    raise ValueError("Классификатор вернул некорректные вероятности")
                for values in probabilities.tolist():
                    distribution = dict(zip(self.labels, values, strict=True))
                    label = max(distribution, key=distribution.get)
                    predictions.append(dict(predicted_label=label, class_probabilities=distribution,
                                            confidence=distribution[label]))
        return predictions

    def predict(self, title="", body=""):
        return self.predict_batch([{"title": title, "body": body}])[0]


def batch_repository(classifier, session, repository, batch_size, limit=None):
    if batch_size < 1:
        raise ValueError("batch_size должен быть положительным")
    endpoint = f"https://api.github.com/repos/{repository}/issues?state=all&sort=created&direction=asc"
    records = (r for r in rest_pages(session, endpoint) if "pull_request" not in r)
    remaining = islice(records, limit)
    while batch := list(islice(remaining, batch_size)):
        for issue, result in zip(batch, classifier.predict_batch(batch, batch_size), strict=True):
            yield dict(repository=repository, issue_number=issue["number"], url=issue["html_url"], **result)


def main(argv=None):
    from rag_pipeline_sequential import fetch_github_issue, positive_int
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--text")
    source.add_argument("--title")
    source.add_argument("--issue-url")
    source.add_argument("--repository", type=repository_name, help="All Issues, output as JSON Lines")
    parser.add_argument("--body", default="")
    parser.add_argument("--checkpoint")
    parser.add_argument("--batch-size", type=positive_int, default=8)
    parser.add_argument("--limit", type=positive_int)
    args = parser.parse_args(argv)
    if args.body and args.title is None:
        parser.error("--body используется с --title")
    if args.limit and not args.repository:
        parser.error("--limit используется с --repository")
    classifier = IssueClassifier(args.checkpoint)
    if args.repository:
        with requests.Session() as session:
            session.headers["User-Agent"] = "IssuePilot"
            if token := os.getenv("GITHUB_TOKEN"):
                session.headers["Authorization"] = f"Bearer {token}"
            for row in batch_repository(classifier, session, args.repository, args.batch_size, args.limit):
                print(json.dumps(row, ensure_ascii=False))
    else:
        issue = fetch_github_issue(args.issue_url) if args.issue_url else {"title": args.title, "body": args.text or args.body}
        row = classifier.predict(issue["title"], issue["body"])
        if args.issue_url:
            row["url"] = issue["url"]
        print(json.dumps(row, ensure_ascii=False))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    try:
        if sys.argv[1:] == ["--_classify_worker"]:
            request = json.load(sys.stdin)
            result = IssueClassifier(request.get("checkpoint")).predict(request["title"], request["body"])
            print(json.dumps(result))
        else:
            main()
    except (OSError, ValueError, RuntimeError) as exc:
        LOG.error("%s", exc)
        sys.exit(1)
