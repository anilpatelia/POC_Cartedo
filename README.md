Agentic JSON Re-contextualizer (LLM-capable)
============================================

What changed
------------
- Optional LLM rewriter using OpenAI (controlled via --use-llm and OPENAI_API_KEY).
- spaCy included (small model) to support later NER heuristics.
- Configurable locked fields via top-level "lockedFields" array in input JSON.
- Basic pytest unit test.

Security & privacy
------------------
- By default the program runs locally and deterministically (heuristic).
- If you enable LLM mode, textual content will be sent to OpenAI. Make sure you are allowed to send the data.

Files
-----
- main.py
- Dockerfile
- requirements.txt
- tests/test_main.py

Run (heuristic)
---------------
python main.py --input ./POC_sim.json --target 1 --output ./output.json --report ./validation_report.json

Run (LLM mode)
--------------
1. Export your OpenAI key:
   export OPENAI_API_KEY="sk-..."

2. Run:
   python main.py --input ./POC_sim.json --target 1 --output ./output.json --report ./validation_report.json --use-llm --openai-model gpt-4o-mini


Testing
-------
pytest tests/test_main.py

Notes
-----
- If you need strict byte-for-byte guarantees for nested locked subtrees, add their JSON Pointer paths to `lockedFields` array in the input JSON (top level).
- The LLM prompt is conservative and asks the model not to introduce new sentences. However, always inspect outputs before trusting them in production.
