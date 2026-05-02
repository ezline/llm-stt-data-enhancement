#!/usr/bin/env python3
"""
Enhance Korean STT transcriptions using an LLM.

Examples:
    echo "환자는 혈압이 정상이고 당뇨가 없습니다" | python scripts/enhance.py --punct
    python scripts/enhance.py input.txt -o output.txt --typo --punct
"""
import argparse
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from llm_stt import TypoDetector, PunctInserter, LLMClient


def main():
    parser = argparse.ArgumentParser(description="LLM-based Korean STT enhancer")
    parser.add_argument("input", nargs="?", help="Input text file (default: stdin)")
    parser.add_argument("-o", "--output", help="Output file (default: stdout)")
    parser.add_argument("--typo", action="store_true", help="Run typo detection & correction")
    parser.add_argument("--punct", action="store_true", help="Run punctuation insertion")
    parser.add_argument("--provider", default="auto", choices=["auto", "openai", "anthropic"])
    parser.add_argument("--model", default=None)
    args = parser.parse_args()

    if not args.typo and not args.punct:
        parser.error("Specify at least one of --typo or --punct")

    client = LLMClient(provider=args.provider, model=args.model)
    typo_det = TypoDetector(client) if args.typo else None
    punct_ins = PunctInserter(client) if args.punct else None

    src = open(args.input, encoding="utf-8") if args.input else sys.stdin
    dst = open(args.output, "w", encoding="utf-8") if args.output else sys.stdout

    try:
        for line in src:
            text = line.rstrip("\n")
            if not text:
                dst.write("\n")
                continue
            if typo_det:
                text = typo_det.correct(text)
            if punct_ins:
                text = punct_ins.insert(text)
            dst.write(text + "\n")
    finally:
        if args.input:
            src.close()
        if args.output:
            dst.close()


if __name__ == "__main__":
    main()
