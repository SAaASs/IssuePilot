# IssuePilot

## Запуск в Windows

В уже настроенном проекте откройте **Start-IssuePilot.cmd**. Скрипт проверит сборку, запустит локальные FastAPI и обработчик задач и откроет [IssuePilot](http://127.0.0.1:8000/). [Swagger UI](http://127.0.0.1:8000/docs) описывает REST API. Если открыли HTML с диска при остановленном сервере, следуйте подсказке на странице.

Скрипт использует PostgreSQL из `DATABASE_URL` или отдельный кластер PostgreSQL 16 на порту 55432 с данными в `%LOCALAPPDATA%\IssuePilot\postgres-dev`. В этом же профиле в каталоге IssuePilot находятся журналы API и worker. Для другого пути к PostgreSQL задайте `DATABASE_URL` или запустите `backend/dev_postgres.ps1` с параметром `-PgBin` в PowerShell.

Для индексации задайте действующий `GITHUB_TOKEN` с доступом на чтение публичных Issues, содержимого и PR. Запустите Qdrant и Ollama. Значения для локальной конфигурации в корневом файле `.env`:

```dotenv
GITHUB_TOKEN=your_token
QDRANT_URL=http://127.0.0.1:6333
OLLAMA_URL=http://127.0.0.1:11434
ISSUEPILOT_OLLAMA_MODEL=glm-4.7-flash
```

Для нового экземпляра Qdrant можно использовать Docker с отдельным томом. При работающем экземпляре достаточно указать его URL.

```powershell
docker run -d --name issuepilot-web-qdrant -p 127.0.0.1:6333:6333 -v issuepilot-web-storage:/qdrant/storage qdrant/qdrant
ollama serve
```

В другом терминале выполните `ollama pull glm-4.7-flash`, если модель отсутствует. После изменения `.env` перезапустите API и worker. Не публикуйте токен и не добавляйте `.env` в git.

При стандартных локальных адресах скрипт запускает установленную Ollama, Docker Desktop и существующий контейнер `issuepilot-web-qdrant` или `qdrant` на образе `qdrant/qdrant`. Для ручного управления используйте `powershell -File .\backend\start.ps1 -SkipLocalServices`. Скрипт не создаёт и не пересоздаёт контейнеры.

Откройте [Диагностику](http://127.0.0.1:8000/#health) или `GET /api/health`. Проверки не загружают модели в GPU. Статус файлов не гарантирует, что для запуска хватит памяти. Перед постановкой задачи в очередь API проверяет PostgreSQL, worker, Qdrant и checkpoint XLM-RoBERTa. Индексация дополнительно требует доступа к GitHub GraphQL, анализ — локальной модели Ollama. При ошибке зависимостей API возвращает 503 с пояснением. Журналы находятся в `api.err.log` и `worker.err.log`.

## Сборка и разработка

Из корня проекта используйте Python 3.12 с существующими ML-зависимостями и Node.js 22. Для нового окружения установите совместимую с GPU сборку PyTorch, затем `transformers`, `sentence-transformers`, `fastembed`, `qdrant-client`, `numpy`, `pyyaml`, `tqdm`, `filelock` и `httpx`. Обученный checkpoint находится в `issuepilot_xlmr`. Для первого запуска BGE-M3, reranker и BM25 нужен доступ к их весам или локальный кэш.

```powershell
.\.venv\Scripts\python -m pip install -r backend/requirements.txt
npm.cmd --prefix frontend ci
npm.cmd --prefix frontend run build
```

Для ручного запуска выполните в двух терминалах по одной команде. В каждом предварительно задайте `DATABASE_URL` либо выполните `. .\backend\dev_postgres.ps1`. При использовании собственного PostgreSQL пользователь должен иметь право создать схему `issuepilot`.

```powershell
.\.venv\Scripts\python -m uvicorn backend.api:app --host 127.0.0.1 --port 8000
.\.venv\Scripts\python -m backend.worker
```

Для разработки интерфейса запустите `npm.cmd --prefix frontend run dev` и откройте адрес Vite. Для обновления интерфейса на порту 8000 после правок повторите сборку. Сервис рассчитан на локальное использование одним пользователем без авторизации.

## Работа с репозиторием

Нажмите «Добавить репозиторий», вставьте HTTPS-адрес публичного проекта и нажмите «Подключить». На странице репозитория запустите «Обновить индекс». В «Результатах» доступны прогресс, отмена и ошибки. После публикации выберите Issue из таблицы или откройте «Анализ Issue» для ввода текста.

В PostgreSQL сохраняются открытые и закрытые Issues, классификация и состояние задач. Поиск использует закрытые Issues с подтверждёнными PR, исправления, корневой README и документы MD, MDX, RST из doc, docs и documentation. Файлы загружаются из GitHub по ревизии без исполнения кода. Веб-индексы создаются в коллекциях `issuepilot_web_<id>_<slot>_*`. Обновление пишет в неактивный слот и публикует его одной транзакцией. Для разных установок с независимыми базами используйте отдельные Qdrant.

Обработчики одной базы делят блокировку GPU. Запускайте их на одной машине. После прерывания worker повторяет незавершённую задачу с начала. Индексация требует места для двух версий. Большие репозитории могут ждать сброса лимита GitHub. Индикатор показывает этапы операции. Для оценки RAG см. [руководство](README_real_issues.md).

## Проверки

```powershell
. .\backend\dev_postgres.ps1
$env:ISSUEPILOT_TEST_ADMIN_DSN = $env:DATABASE_URL
.\.venv\Scripts\python -m unittest backend.test_web test_issue_classifier test_evaluate_real_issues test_github_issues test_issue_solutions test_rag_pipeline_sequential test_rag_pipeline test_mdx_parser
```

Интеграционные тесты создают и удаляют собственную временную базу, поэтому требуют право CREATEDB. Без переменной `ISSUEPILOT_TEST_ADMIN_DSN` они пропускаются.
