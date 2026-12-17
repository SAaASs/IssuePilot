# Документация и оценка поиска

Запускайте команды из корня IssuePilot в активированном окружении Python. Для локального индексатора нужен отдельный checkout `langchain-docs/` с подкаталогом `src/`. Веб-приложение получает документы через GitHub и не требует этого checkout.

## Предпросмотр MDX

```powershell
python -m unittest test_mdx_parser
python mdx_parser.py --repo langchain-docs --file src/oss/langchain/short-term-memory.mdx --language python
python index_langchain_docs.py --dry-run
```

Последняя команда загружает модель и обновляет локальные отчёты разбора без записи в Qdrant. Парсер раскрывает самостоятельные компоненты из простых default-импортов snippets. JavaScript не выполняется. Неразрешённые ссылки отражаются в `langchain_docs_mdx_parse_report.json`. Текст вне вкладок общий для языковых вариантов. Длинные блоки кода делятся по строкам и могут требовать соседних фрагментов.

## Локальный индекс CLI

Для **новой** коллекции `documentation` выполните команды последовательно.

```powershell
python index_langchain_docs.py
python add_bm25_to_qdrant.py
python hybrid_search_docs.py "How can I add short-term memory to an agent?" --language python
```

После прерывания повторите соответствующую команду с тем же снимком документов. Сохраните файлы `.langchain_docs_index_checkpoint.json` и `.bm25_backfill_checkpoint.json`. Флаг `--reset` удаляет коллекцию документации, включая sparse-векторы. Для обычного поиска он не нужен. При изменении состава документов сначала проверьте резервную копию и совместимость индекса. После отдельной пересборки dense-векторов предусмотрен `add_bm25_to_qdrant.py --rebuild`.

## Оценка

Для набора из 20 вопросов используйте `evaluate_retrieval.py` с подкомандами `prepare`, `annotate`, `evaluate`. Сохраните проверенную разметку и результаты предыдущего запуска перед повторной подготовкой.

Для синтетических вопросов выберите отдельный каталог для каждого индекса.

```powershell
python generate_synthetic_retrieval.py --model glm-4.7-flash --count 20 --out synthetic_eval_new
python evaluate_synthetic_retrieval.py --out synthetic_eval_new
```

Пример создаёт слабую разметку по исходному фрагменту. После изменения идентификаторов фрагментов оценка ChunkHit требует новой выборки. Для анализа реальных исправлений см. [историческую оценку](real_issues.md).
