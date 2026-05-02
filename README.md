# LLM-based Korean STT Data Enhancement

LLM-powered pipeline for improving Korean Speech-to-Text transcription quality.  
Supports **OpenAI (GPT)** and **Anthropic (Claude)** — swap with one line.

---

## Features

### 1. Typo Detection
Finds transcription errors that rule-based systems miss — homophones, wrong particles, garbled medical terms.

```
input:  환자의 혈합 수치가 높아서 약을 처방했습니다
              ^^
error:  '혈합' → '혈압' (혈압의 오인식)
output: 환자의 혈압 수치가 높아서 약을 처방했습니다
```

### 2. Punctuation Insertion
Adds commas and periods to raw STT output (which has no punctuation by default).

```
input:  안녕하세요 고객님 오늘 문의하신 사항에 대해 안내해 드리겠습니다 먼저 계좌번호를 확인해 주시겠어요
output: 안녕하세요, 고객님. 오늘 문의하신 사항에 대해 안내해 드리겠습니다. 먼저 계좌번호를 확인해 주시겠어요?
```

---

## Installation

```bash
pip install anthropic          # for Claude
# or
pip install openai             # for GPT
```

Set your API key:
```bash
export ANTHROPIC_API_KEY=sk-...
# or
export OPENAI_API_KEY=sk-...
```

---

## Usage

### Python API

```python
from llm_stt import TypoDetector, PunctInserter, LLMClient

client = LLMClient(provider="auto")   # auto-detects from env var

# Typo detection
detector = TypoDetector(client)
errors = detector.detect("환자의 혈합 수치가 높습니다")
# [{"original": "혈합", "suggestion": "혈압", "reason": "혈압의 오인식"}]

corrected = detector.correct("환자의 혈합 수치가 높습니다")
# "환자의 혈압 수치가 높습니다"

# Punctuation insertion
inserter = PunctInserter(client)
inserter.insert("안녕하세요 반갑습니다 오늘 날씨가 좋네요")
# "안녕하세요, 반갑습니다. 오늘 날씨가 좋네요."

# Switch provider explicitly
client = LLMClient(provider="anthropic", model="claude-haiku-4-5-20251001")
client = LLMClient(provider="openai", model="gpt-4o-mini")
```

### CLI

```bash
# Punctuation insertion via stdin
echo "안녕하세요 고객님 잠시만 기다려 주세요" | python scripts/enhance.py --punct

# Typo correction + punctuation on a file
python scripts/enhance.py input.txt -o output.txt --typo --punct

# Use a specific provider
python scripts/enhance.py input.txt --punct --provider anthropic
```

---

## Project Structure

```
llm-stt-data-enhancement/
├── llm_stt/
│   ├── client.py          # LLM client (OpenAI / Anthropic)
│   ├── typo_detector.py   # transcription error detection & correction
│   └── punct_inserter.py  # punctuation insertion
├── prompts/
│   ├── typo_detection.txt # system prompt for typo detection
│   └── punct_insertion.txt# system prompt for punctuation
├── scripts/
│   └── enhance.py         # CLI entry point
├── notebooks/
│   └── demo.ipynb         # interactive demo
└── requirements.txt
```

---

## Background

Korean STT systems output raw text without punctuation, and domain-specific errors (especially in medical contexts) are hard to catch with dictionary-based spell checkers.  
LLMs understand sentence context and domain vocabulary, making them effective for both tasks.  
This toolkit was developed based on experience processing large-scale Korean medical and call-center speech datasets.
