# Airline Voice Feedback Agent

MLC (Africa) × Intron Agentic Voice AI Challenge — DLI 2026 submission.

A voice agent for African airline/airport customer feedback (baggage,
delay, cancellation, staff conduct, compliments) that understands
English mixed with Yoruba, Swahili, or Amharic, classifies the feedback,
routes it to the right desk as an actual ticket, and replies out loud.

## Why these 3 languages

Yoruba (Nigeria), Swahili (Kenya/Tanzania), Amharic (Ethiopia) — three of
Africa's busiest airline hub countries (Lagos, Nairobi, Addis Ababa), each
confirmed as a supported Sahara STT language code (`yo`, `sw`, `am`) at
https://docs.voice.intron.io/docs/stt/supported-languages.

Sahara v2.5's code-switching support is fundamentally **bilingual pairing**
(12 African language pairs) plus a single specific trilingual model —
so this project treats "3 languages, 3 countries" as **3 separate
English-plus-one-local-language pairs**, not one utterance mixing three
languages at once. That's both more realistic (matches how code-switching
actually happens) and matches what Sahara is actually benchmarked for.

## Architecture

```
audio ──▶ SaharaASR ──▶ transcript ──▶ FeedbackClassifier ──▶ ClassificationResult
                                              │                (category, sentiment,
                                              │                 urgency, entities)
                                              ▼
                                        FeedbackRouter ──▶ Ticket (routed, persisted)
                                              │
                                              ▼
                                   build_confirmation() ──▶ SaharaTTS ──▶ spoken reply
```

Offline, in parallel: `benchmark/runner.py` runs the same audio through
**Sahara + faster-whisper (Whisper large-v3) + MMS (facebook/mms-1b-all)**
— three genuinely different architectures — and scores WER/CER plus an
LLM-judged "meaning preserved" score, broken down per language pair. This
satisfies the required 3-model benchmark deliverable without tripling
latency on every live request.

## Setup

```bash
cd airline_voice_agent
pip install -r requirements.txt
cp .env.example .env   # then fill in your keys
```

Required environment variables (see `.env.example`):
- `INTRON_API_KEY` — from https://voice.intron.io/v2/developers after
  requesting Sahara access via the challenge/credit form
- `OPENAI_API_KEY` — used for the classifier and the benchmark's meaning-judge

## Run the demo

```bash
python app_gradio.py
```

In Colab:

```python
!pip install -r requirements.txt
import os
os.environ["INTRON_API_KEY"] = "..."
os.environ["OPENAI_API_KEY"] = "..."

from app_gradio import build_demo
build_demo().launch(share=True)
```

## Run the tests

```bash
pytest tests/ -v
```

34 tests cover the router, responder, WER/CER metrics, schema validation,
and the Sahara client's request/response handling (mocked HTTP — no
network or API key needed). The heavier ASR backends (`faster-whisper`,
MMS) are lazily imported inside their classes specifically so this test
suite runs without needing torch/transformers installed.

## Benchmark status

The three-model benchmark harness is in `benchmark/`, with a loader for the
AfriSwitch dataset. Benchmark results are not published in this repository yet.

## Known limitations

- The classifier is prompted, not trained, because no labeled ticket data
  exists yet. Requests outside the five categories get forced into the closest
  one. In testing, a question about recovering forgotten earbuds went to the
  compliments queue. An "unsure" route to a person is the planned next step.
- There is no airport-specific code-switched speech dataset, so performance on
  real airport audio is untested, especially for Swahili and Amharic.
