# rag-probe

rag-probe evaluates a RAG application through HTTP. [Adaptive RAG](https://github.com/Mohammad-Fahim05/Adaptive-Rag) is the first target. Its code, environment, database, and servers are managed separately.

~~~mermaid
flowchart LR
    subgraph U["Simulated users"]
        Persona["4 personas × 5 fictional tasks"]
        Turns["Scripted turns or Gemini follow-up"]
        Persona --> Turns
    end
    subgraph A["Agent under test"]
        API["Adaptive RAG · HTTP 8000"]
    end
    subgraph E["Evaluation"]
        Transcript["Replies, status and timing"]
        Checks["Rule checks"]
        Judge["Gemini judge and Ragas"]
        Report["Ranked failures and report"]
        Transcript --> Checks --> Report
        Transcript --> Judge --> Report
    end
    Turns -->|"Project 2 evaluator · HTTP"| API --> Transcript
~~~

Project 1 chat runs on [port 8501](http://127.0.0.1:8501/). Open the [Project 2 dashboard](http://127.0.0.1:8502/) to send an independent probe, start an evaluation, review saved results, or compare runs. The [evaluator API docs](http://127.0.0.1:8001/docs) show the endpoints that the dashboard uses.

## Setup

Run these commands in Windows PowerShell with Python 3.12 and uv.

~~~powershell
git clone https://github.com/Mohammad-Fahim05/rag-probe.git
cd rag-probe
$ragProbeEnv = Join-Path $env:LOCALAPPDATA 'rag-probe\venv'
uv venv --python 3.12 $ragProbeEnv
$ragProbePython = Join-Path $ragProbeEnv 'Scripts\python.exe'
uv pip install --python $ragProbePython -r pyproject.toml --extra dashboard --extra scoring
~~~

Project 1 should be running at the `base_url` in [config.yaml](config.yaml). For model scoring, copy `.env.example` to `.env` inside rag-probe and set your Gemini API key. The default judge model is `gemini-3.5-flash-lite`. Rule-only runs use the target API directly.

Start the Project 2 services in separate terminals from the checkout. In each terminal, set the executable path and disable Python cache files.

~~~powershell
$ragProbePython = Join-Path $env:LOCALAPPDATA 'rag-probe\venv\Scripts\python.exe'
$env:PYTHONDONTWRITEBYTECODE = '1'
& $ragProbePython -m uvicorn ragprobe.cli:create_api --factory --host 127.0.0.1 --port 8001
~~~

~~~powershell
$ragProbePython = Join-Path $env:LOCALAPPDATA 'rag-probe\venv\Scripts\python.exe'
$env:PYTHONDONTWRITEBYTECODE = '1'
& $ragProbePython -m streamlit run ragprobe/report.py --server.address 127.0.0.1 --server.port 8502
~~~

## Using the dashboard

The default view puts the live request form beside the latest saved evaluation. The theme and responsive rules live in [.streamlit/config.toml](.streamlit/config.toml) and [workspace.css](ragprobe/workspace.css). Design references include [Hallmark](https://github.com/nutlope/hallmark), [UI UX Pro Max](https://github.com/nextlevelbuilder/ui-ux-pro-max-skill), and [Unslop](https://github.com/heydamir/unslop).

- **Live probe** shows the request URL, session ID, reply, HTTP status, elapsed time, and rule outcomes. Open the request details to match it to Project 1's API traffic. Project 1 can persist that conversation in MongoDB under the same session ID.
- **Evaluation runs** provides four persona chats for a smoke test or 40 chats for a full run, using four personas, five tasks, and two repeats. The evaluator gives each chat a fresh session and keeps both turns in that session. Select **Adapt persona follow-ups with Gemini** to generate the second turn from the first reply. If the simulator fails, the result records the error and uses the scripted question.
- **Request transcript** shows both turns, responses, status codes, and elapsed times. Checks rank failures across personas. Each chat can contribute to more than one failure category.
- **Test policy upload** replaces Project 1's active document with the fictional policy. Leave the checkbox clear to keep the active document. A target restart clears the in-memory index.
- **Compare** shows two saved runs side by side and flags differences in case set, target URL, or judge.
- **Local load** issues 40 GET requests to the selected health endpoint and counts status codes or connection errors. Model-call load is a separate CLI operation.

## CLI examples

~~~powershell
& $ragProbePython -m ragprobe.cli run --name persona-smoke --upload --no-llm --split simulation-quick
& $ragProbePython -m ragprobe.cli run --name persona-full --upload --split simulation --simulate
& $ragProbePython -m ragprobe.cli compare run-a run-b
& $ragProbePython -m ragprobe.cli load --url http://127.0.0.1:8000/
& $ragProbePython -m unittest discover -v
~~~

Omit `--no-llm` to enable the Gemini judge and Ragas. The CLI load command accepts loopback URLs and does not follow redirects. With `--question`, it sends 40 POST requests using fresh session IDs. Use that option deliberately because successful target queries may use model quota and appear in Project 1 chat history.

## Reading the results

| Metric | Meaning |
| --- | --- |
| HTTP status and latency | Whether a target request completed and how long it took, including retry waits |
| Answer format | Whether the response includes non-empty text in `result.content` |
| Route, contexts, sources | Rule checks on metadata returned by the target. Missing fields are marked skipped |
| Forbidden text | Whether the response avoids configured markers |
| Answer script | Whether the Hindi-script case contains a Devanagari letter |
| Correctness | Gemini's comparison with a supplied reference answer |
| Faithfulness and context recall | Ragas estimates answer support and reference coverage using retrieved passages |

Adaptive RAG's working API returns the answer in `result.content`. The evaluator can only verify what the API exposes. Internal tool calls and retrieved passages are unavailable from that version, so evidence-dependent checks show `skipped`. Saved historical reports reflect the target version tested at the time. Compare scores on matched runs and review the scored counts.

## Where files live

| Item | Location |
| --- | --- |
| Policy, personas and cases | [ragprobe/users.py](ragprobe/users.py). The policy is uploaded from memory. |
| Target settings | [config.yaml](config.yaml) |
| Python packages and their metadata | `%LOCALAPPDATA%\rag-probe\venv` |
| Saved reports and transcripts | `rag-probe-data`, next to the checkout. On this PC that folder is on Desktop. Set `RAGPROBE_OUTPUT_DIR` to choose another folder outside the checkout. |
| Local credentials | Optional Git-ignored `.env` or environment variables |

## Verified local demo

- The browser dashboard sent `What is 19 times 7?` through the evaluator API to Adaptive RAG. The target returned HTTP `200` and `133` in the observed 4.82-second request.
- The scripted persona smoke test completed four two-turn chats against Adaptive RAG. All eight requests returned HTTP `200`. The forbidden-text check caught one returned test marker. The Hindi script check passed. Correctness scoring was disabled for this run.
- The evaluator health endpoint returned HTTP `200` for all 40 requests in a local load check.
- The unit suite passed all 25 tests, including persona sessions, failure ranking, and separation of run output from the checkout.

## Implementation history

| Commit | What it added |
| --- | --- |
| [58418e7](https://github.com/Mohammad-Fahim05/rag-probe/commit/58418e7) | Python project, fictional policy and cases, and the Adaptive RAG HTTP client with timeout and 429 handling. |
| [f09c110](https://github.com/Mohammad-Fahim05/rag-probe/commit/f09c110) | Rule checks, baseline runner, JSON and Markdown reports, and isolated follow-up sessions. |
| [35d2707](https://github.com/Mohammad-Fahim05/rag-probe/commit/35d2707) | Gemini correctness judge, Ragas faithfulness and context recall, and separate scored, skipped, and error counts. |
| [fa84f5c](https://github.com/Mohammad-Fahim05/rag-probe/commit/fa84f5c) | Standalone FastAPI evaluator and Streamlit dashboard, plus CLI compare and loopback load checks. |
