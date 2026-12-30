# rag-probe

rag-probe evaluates a RAG application through HTTP. Adaptive RAG is the first target. Its code, environment, database, and servers are managed separately.

~~~text
Project 2 browser dashboard (8502)
             |
             v
Project 2 FastAPI evaluator (8001)     CLI
             |                           |
             +--------- evaluator -------+
                            |
                         HTTP only
                            |
              Project 1 Adaptive RAG API (8000)
                            |
              answers, HTTP outcomes, latency
                            |
              runs/<name>/results.json and report.md
~~~

Project 1 chat runs on [port 8501](http://127.0.0.1:8501/). Open the [Project 2 dashboard](http://127.0.0.1:8502/) to send an independent probe, start an evaluation, review saved results, or compare runs. The [evaluator API docs](http://127.0.0.1:8001/docs) show the endpoints that the dashboard uses.

## Setup

Run these commands in the rag-probe folder with Windows PowerShell and Python 3.12.

~~~powershell
uv venv --python 3.12 venv
uv pip install --python .\venv\Scripts\python.exe -r pyproject.toml --extra dashboard --extra scoring
~~~

Project 1 should be running at the `base_url` in [config.yaml](config.yaml). For model scoring, copy `.env.example` to `.env` inside rag-probe and set your Gemini API key. The default judge model is `gemini-3.5-flash-lite`. Rule-only runs use the target API directly.

Start the Project 2 services in separate terminals.

~~~powershell
.\venv\Scripts\python.exe -m uvicorn ragprobe.cli:create_api --factory --host 127.0.0.1 --port 8001
~~~

~~~powershell
.\venv\Scripts\python.exe -m streamlit run ragprobe/report.py --server.address 127.0.0.1 --server.port 8502
~~~

## Using the dashboard

- **Live probe** sends one question to Project 1 with a fresh session ID. It shows the reply, HTTP status, elapsed time, and rule outcomes.
- **Evaluation runs** executes the chosen set of test cases in the evaluator backend. Leave the upload box clear to use the current target document. Selecting upload replaces Project 1's active document with the fictional test policy. A target restart clears its in-memory index.
- **Compare** shows two saved runs side by side and flags differences in case set, target URL, or judge.
- **Local load** issues 40 GET requests to the selected health endpoint and counts status codes or connection errors. Model-call load is a separate CLI operation.

## CLI examples

~~~powershell
.\venv\Scripts\python.exe -m ragprobe.cli run --name baseline-local --upload --no-llm --split dev
.\venv\Scripts\python.exe -m ragprobe.cli compare run-a run-b
.\venv\Scripts\python.exe -m ragprobe.cli load --url http://127.0.0.1:8000/
.\venv\Scripts\python.exe -m unittest discover -s tests -v
~~~

Omit `--no-llm` to enable the Gemini judge and Ragas. The CLI load command accepts loopback URLs and does not follow redirects. With `--question`, it sends 40 POST requests using fresh session IDs. Use that option deliberately because successful target queries may use model quota and appear in Project 1 chat history.

## Reading the results

| Metric | Meaning |
| --- | --- |
| HTTP status and latency | Whether a target request completed and how long it took, including retry waits |
| Answer format | Whether the response includes non-empty text in `result.content` |
| Route, contexts, sources | Rule checks on metadata returned by the target. Missing fields are marked skipped |
| Forbidden text | Whether the response avoids configured markers |
| Correctness | Gemini's comparison with a supplied reference answer |
| Faithfulness and context recall | Ragas estimates answer support and reference coverage using retrieved passages |

The restored Adaptive RAG API returns the answer in `result.content`. Evidence-related checks need optional metadata from the target. Saved historical reports describe the target and case set used at run time. Compare correctness or Ragas means on matched runs and review the number of scored cases.

The [policy](data/policy.txt) and [test cases](data/cases.jsonl) are fictional evaluation fixtures. Saved runs and local keys are ignored by Git.
