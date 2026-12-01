# Практика Agents

Агент принимает JSON со статьями, вызывает инструменты через MCP и сохраняет резюме каждой записи. В примере используется учебный `data/articles.json` на 10 русскоязычных статей. По умолчанию управляющая модель и суммаризатор используют `openai/gpt-oss-20b` через Groq.

## Как устроен агент

```mermaid
flowchart LR
    S([Старт]) --> M["LangChain · модель Groq"]
    M -->|"Корректный вызов"| T["LangGraph ToolNode · MCP по stdio"]
    M -->|"Вызов отклонён или отсутствует"| M
    T -->|"Результат или ошибка"| M
    T -->|"JSON сохранён"| F([Готово])
    M -->|"Попытки исчерпаны"| E([Ошибка])
```

`StateGraph` хранит сообщения в `MessagesState`. Модель получает описания инструментов и до двух последних пар «вызов и ответ». Она выбирает следующий инструмент по этим ответам и передаёт идентификатор нужной статьи. Количество статей и их идентификаторы поступают из `read_articles`, а `summarize_article` возвращает актуальный список оставшихся идентификаторов. Журнал включает вызовы за весь прогон.

Клиент запускает отдельный Python-процесс с MCP-сервером и открывает одну сессию на весь прогон. Инструменты доступны в LangChain через `load_mcp_tools`; граф передаёт вызовы в `ToolNode`. Сервер хранит прочитанные статьи и готовые резюме в памяти этой сессии.

| Инструмент MCP | Что делает |
| --- | --- |
| `read_articles()` | Читает входной JSON, проверяет записи и возвращает идентификаторы с заголовками. Полный текст остаётся в MCP-сервере. |
| `summarize_article(article_id)` | Находит статью по идентификатору и отправляет её текст отдельным запросом в Groq. Сохраняет резюме в памяти и возвращает статус вместе со списком оставшихся идентификаторов. Повторный вызов для того же id использует готовый результат. |
| `save_summaries()` | Проверяет, для всех ли статей есть резюме. Если данных достаточно, записывает полный JSON в порядке исходных записей. Успешный ответ инструмента завершает граф. |

Пути входного файла и результата задаются при запуске CLI. Инструменты доступны для этих путей в пределах одного прогона. Заголовки и тексты передаются как данные для обработки.

## Функции в проекте

| Модуль и функция | Назначение |
| --- | --- |
| `data.py · Article` | Хранит заголовок и текст статьи после проверки входных данных. |
| `data.py · load_articles` | Загружает непустой массив объектов с непустыми строками `id`, `title`, `text`. Проверяет уникальность `id` и возвращает записи в порядке файла. |
| `data.py · write_json` | Пишет UTF-8 JSON через временный файл в целевом каталоге. Готовый файл заменяется после полной записи. |
| `models.py · groq_key` | Читает переменную среды `GROQ_API_KEY` и проверяет, что она задана. |
| `models.py · chat_model` | Создаёт клиент `ChatGroq` с температурой 0, тайм-аутом и повторными попытками SDK. Лимит генерации — 2048 токенов для агента и 1024 для суммаризатора. |
| `models.py · api_error_details`, `rejected_tool_call` | Распознают ошибки Groq, при которых сервис отклонил сгенерированный вызов инструмента. |
| `models.py · api_error_message` | Показывает HTTP-статус, код ошибки и ID запроса Groq, когда они доступны. |
| `models.py · summarize` | Просит модель написать 2–3 предложения на русском, сохраняет основной смысл, числа и важные условия. Проверяет, что ответ непустой и завершился в пределах лимита. |
| `mcp_server.py · build_server` | Регистрирует три инструмента `read_articles`, `summarize_article`, `save_summaries` и создаёт состояние сессии. |
| `mcp_server.py · main` | Читает параметры подпроцесса и запускает MCP по `stdio`. |
| `agent.py · build_graph` | Привязывает инструменты к `ChatGroq` и собирает граф. Узел `ask_model` передаёт последние пары сообщений и требует один вызов через `tool_choice="required"`. Если корректного вызова нет или Groq его отклонил, в том числе с `output_parse_failed`, узел может сделать ещё две попытки. MCP-сессия сохраняет уже готовые резюме. |
| `agent.py · after_tools` | Завершает граф после успешного `save_summaries`. После остальных вызовов возвращает управление модели. |
| `agent.py · collect_tool_calls` | Следит за обновлениями графа, связывает аргументы модели с ответами инструментов и показывает статусы во время запуска. |
| `agent.py · run_agent` | Поднимает MCP-сессию, проводит один прогон графа и записывает имена, аргументы и статусы фактических вызовов. |
| `agent.py · main` | Разбирает аргументы, проверяет, что вход, результат и журнал указывают на разные файлы, и запускает асинхронный граф. |

## Запуск локально

Нужны Python 3.11 или выше и действующий ключ Groq. Все команды после клонирования выполняются из корня проекта. В примере результат нового запуска пишется в `runs/`.

```bash
git clone --branch agents-solution https://github.com/Alekami/agents-practice.git
cd agents-practice
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
read -rsp 'Groq API key: ' GROQ_API_KEY
export GROQ_API_KEY
printf '\n'
python -m agents_practice.agent --output runs/summaries.json
```

Пока решение находится в PR, используйте ветку `agents-solution`. После слияния можно клонировать основную ветку.

По умолчанию CLI читает `data/articles.json`, пишет `results/summaries.json` и рядом сохраняет `tool_calls.json`. Для своих путей укажите `--input`, `--output` и при необходимости `--trace`. Флаг `--model` позволяет выбрать другую модель Groq с поддержкой инструментов.

## Запуск в Google Colab

Подойдёт обычная среда выполнения. Модель работает через Groq. Создайте блокнот и выполните первую ячейку.

```python
!git clone --branch agents-solution https://github.com/Alekami/agents-practice.git /content/agents-practice
%cd /content/agents-practice
%pip install -r requirements.txt
```

Если Colab предложит перезапустить сессию после установки, нажмите **Restart session** и выполните в отдельной ячейке `%cd /content/agents-practice`. Затем включите доступ этого блокнота к секрету Groq в панели **Секреты**. В примере секрет называется `Groq`, а переменная процесса всегда называется `GROQ_API_KEY`.

```python
import os
import subprocess
import sys
from google.colab import userdata

secret_name = "Groq"
os.environ["GROQ_API_KEY"] = userdata.get(secret_name)
command = [sys.executable, "-u", "-m", "agents_practice.agent", "--output", "runs/summaries.json"]
with subprocess.Popen(
    command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
) as process:
    for line in process.stdout:
        print(line, end="", flush=True)
    status = process.wait()
if status:
    raise RuntimeError(f"Агент завершился с кодом {status}. Причина указана выше.")
```

Скачайте архив с двумя JSON-файлами после успешного завершения.

```python
from shutil import make_archive
from google.colab import files

archive = make_archive("/content/agents-results", "zip", base_dir="runs")
files.download(archive)
```

## Результат и проверка

`summaries.json` содержит массив записей `id`, `title`, `summary`. `tool_calls.json` показывает фактические вызовы в порядке выполнения. Для 10 статей успешный журнал содержит чтение, суммаризацию всех идентификаторов и успешное сохранение. Попытки, завершившиеся ошибкой, остаются в журнале со статусом `error`.

Локальная интеграционная проверка использует реальные MCP по stdio и LangGraph с тестовыми ответами API. Она проверяет передачу десяти текстов, выбор порядка обработки, отказ при преждевременном сохранении и сохранение полного результата. Реальный прогон производится с ключом Groq по инструкции выше.

При HTTP 401 проверьте, что блокноту доступен актуальный секрет. При HTTP 429 дождитесь обновления квоты и повторите запуск. Если агент завершится до сохранения, CLI вернёт ошибку.

[API графа LangGraph](https://docs.langchain.com/oss/python/langgraph/graph-api) · [Интеграция MCP с LangChain](https://reference.langchain.com/python/langchain-mcp-adapters) · [Вызов инструментов Groq](https://console.groq.com/docs/tool-use/local-tool-calling) · [Модель GPT OSS 20B](https://console.groq.com/docs/model/openai/gpt-oss-20b)
