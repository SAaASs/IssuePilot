import json
from dotenv import load_dotenv
import os
load_dotenv()
from pathlib import Path

import pandas as pd
import requests

API_URL = "https://api.github.com/repos/run-llama/llama_index/issues"
OUTPUT_FILE = Path("output2.csv")
SAVE_EVERY_PAGES = 5
COLUMNS = ["number", "title", "text", "labels", "created_at", "state", "html_url"]


def save_data(records: list[dict]) -> None:
    """Сохранить уже собранные данные (включая промежуточный результат)."""
    df = pd.DataFrame(records, columns=COLUMNS)
    df.to_csv(OUTPUT_FILE, index=False, encoding="utf-8-sig")
    print(f"Сохранено {len(df)} issues в {OUTPUT_FILE}")


def main() -> None:
    records = []
    url = API_URL
    params = {"state": "all", "per_page": 100}
    page = 71

    with requests.Session() as session:
        session.headers.update({
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
            "User-Agent": "IssuePilot-Data-Collector",
        })
        token = os.getenv("GITHUB_TOKEN")
        if token:
            session.headers["Authorization"] = f"Bearer {token}"

        try:
            while url:
                response = session.get(url, params=params, timeout=(10, 30))
                response.raise_for_status()
                issues = response.json()

                if not isinstance(issues, list):
                    raise ValueError("API вернул не список Issues")
                if not issues:
                    break

                for issue in issues:
                    if "pull_request" in issue:
                        continue

                    labels = [label["name"] for label in issue.get("labels", [])]
                    records.append({
                        "number": issue["number"],
                        "title": issue.get("title") or "",
                        "text": issue.get("body") or "",
                        "labels": json.dumps(labels, ensure_ascii=False),
                        "created_at": issue.get("created_at"),
                        "state": issue.get("state"),
                        "html_url": issue.get("html_url"),
                    })

                page += 1
                print(f"Страница {page}: собрано {len(records)} issues; "
                      f"запросов осталось: {response.headers.get('X-RateLimit-Remaining', '?')}")

                if page % SAVE_EVERY_PAGES == 0:
                    save_data(records)

                # GitHub сам сообщает URL следующей страницы в HTTP-заголовке Link.
                url = response.links.get("next", {}).get("url")
                params = None  # Параметры уже включены в URL следующей страницы.

        except (requests.RequestException, ValueError) as error:
            print(f"Загрузка прервана: {error}")
            print("Уже полученные записи будут сохранены в CSV.")
            if isinstance(error, requests.HTTPError) and error.response is not None:
                print("API:", (error.response.text or "")[:300])
        finally:
            if records:
                save_data(records)
            elif page == 0:
                print("Данные не получены; файл не изменён.")


if __name__ == "__main__":
    main()
