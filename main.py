import argparse
import json
import time
import copy
import re
import os
from typing import Any, Dict, List, Tuple, Optional

# Optional imports (may not be available if not in requirements)
try:
    import openai
except Exception:
    openai = None

try:
    import spacy
    from spacy.tokens import Doc
except Exception:
    spacy = None

# ------------------------------
# Utilities
# ------------------------------
def load_json(path: str) -> Any:
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)

def save_json(path: str, data: Any) -> None:
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2, ensure_ascii=False)

def deep_schema_signature(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: deep_schema_signature(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return ["list", len(obj), deep_schema_signature(obj[0]) if obj else None]
    else:
        return type(obj).__name__

# ------------------------------
# Logger
# ------------------------------
class Logger:
    def __init__(self):
        self.lines = []
    def info(self, msg: str):
        self.lines.append(f"[INFO] {msg}")
        print(f"[INFO] {msg}")
    def debug(self, msg: str):
        self.lines.append(f"[DEBUG] {msg}")

# ------------------------------
# Heuristic Generator (original behavior)
# ------------------------------
class HeuristicGenerator:
    def __init__(self, logger: Logger):
        self.logger = logger

    def find_proper_nouns(self, text: str) -> List[str]:
        tokens = re.findall(r"\b[A-Z][a-zA-Z0-9'’\-]{2,}\b", text)
        seen = set(); out = []
        for t in tokens:
            if t not in seen:
                seen.add(t)
                out.append(t)
        return out

    def build_replacements(self, source_text: str, target_text: str) -> Dict[str,str]:
        src = self.find_proper_nouns(source_text)
        tgt = self.find_proper_nouns(target_text)
        self.logger.debug(f"heuristic source nouns: {src}")
        self.logger.debug(f"heuristic target nouns: {tgt}")
        replacements = {}
        for i, s in enumerate(src):
            replacements[s] = tgt[i] if i < len(tgt) else (tgt[0] if tgt else s + "_NEW")
        return replacements

    def apply_replacements_in_string(self, s: str, mapping: Dict[str,str]) -> str:
        if not mapping or not isinstance(s, str):
            return s
        for old, new in mapping.items():
            s = re.sub(rf"\b{re.escape(old)}\b", new, s)
            s = re.sub(rf"{re.escape(old)}’s", f"{new}’s", s)
            s = re.sub(rf"{re.escape(old)}'s", f"{new}'s", s)
        return s

    def recontextualize(self, data: Any, mapping: Dict[str,str], locked_paths: List[str]) -> Tuple[Any, List[str]]:
        changed_paths = []
        def _walk(obj, path=""):
            if isinstance(obj, dict):
                out = {}
                for k, v in obj.items():
                    p = f"{path}/{k}"
                    if any(p.startswith(lp) for lp in locked_paths):
                        out[k] = copy.deepcopy(v); continue
                    out[k] = _walk(v, p)
                return out
            elif isinstance(obj, list):
                out = []
                for i, v in enumerate(obj):
                    p = f"{path}/{i}"
                    if any(p.startswith(lp) for lp in locked_paths):
                        out.append(copy.deepcopy(v)); continue
                    out.append(_walk(v, p))
                return out
            elif isinstance(obj, str):
                new_s = self.apply_replacements_in_string(obj, mapping)
                if new_s != obj:
                    changed_paths.append(path)
                return new_s
            else:
                return copy.deepcopy(obj)
        return _walk(data, ""), changed_paths

# ------------------------------
# LLM Generator (calls OpenAI if available)
# ------------------------------
class LLMGenerator:
    def __init__(self, logger: Logger, model: str = "gpt-4o-mini", max_tokens: int = 1024):
        self.logger = logger
        self.model = model
        self.max_tokens = max_tokens
        if openai and os.getenv("OPENAI_API_KEY"):
            openai.api_key = os.getenv("OPENAI_API_KEY")
        else:
            logger.info("OpenAI not configured; LLMGenerator will not function without OPENAI_API_KEY.")

    def rewrite_string(self, text: str, target_context: str) -> str:
        """
        Ask the LLM to rewrite `text` in the context of `target_context`.
        We instruct it to only change named entities and references, and preserve JSON-friendly content.
        """
        if openai is None or not os.getenv("OPENAI_API_KEY"):
            self.logger.info("OpenAI API key missing — falling back to returning original text.")
            return text

        prompt = (
            "You are a careful JSON rewriter. Given an original text and a target scenario context, "
            "rewrite the original text to fit the target scenario. "
            "Only modify surface-level named entities and context-specific strings (company names, locations, "
            "product names), while preserving grammar, punctuation, formatting, and any numeric tokens. "
            "Do NOT add new sentences or change meaning beyond replacing names/locations to match the target.\n\n"
            "Original text:\n"
            f"{text}\n\n"
            "Target scenario text (use this to map entities):\n"
            f"{target_context}\n\n"
            "Provide only the rewritten text as the response (no commentary)."
        )
        try:
            # Use ChatCompletion style - safe for many models
            resp = openai.ChatCompletion.create(
                model=self.model,
                messages=[{"role":"user","content":prompt}],
                max_tokens=self.max_tokens,
                temperature=0.0,
            )
            out = resp['choices'][0]['message']['content'].strip()
            return out
        except Exception as e:
            self.logger.info(f"LLM call failed: {e}; falling back to original text.")
            return text

    def recontextualize(self, data: Any, target_context: str, locked_paths: List[str]) -> Tuple[Any, List[str]]:
        changed_paths = []
        def _walk(obj, path=""):
            if isinstance(obj, dict):
                out = {}
                for k, v in obj.items():
                    p = f"{path}/{k}"
                    if any(p.startswith(lp) for lp in locked_paths):
                        out[k] = copy.deepcopy(v); continue
                    out[k] = _walk(v, p)
                return out
            elif isinstance(obj, list):
                out = []
                for i, v in enumerate(obj):
                    p = f"{path}/{i}"
                    if any(p.startswith(lp) for lp in locked_paths):
                        out.append(copy.deepcopy(v)); continue
                    out.append(_walk(v, p))
                return out
            elif isinstance(obj, str):
                rewritten = self.rewrite_string(obj, target_context)
                if rewritten != obj:
                    changed_paths.append(path)
                return rewritten
            else:
                return copy.deepcopy(obj)
        return _walk(data, ""), changed_paths

# ------------------------------
# Verifier
# ------------------------------
class Verifier:
    def __init__(self, logger: Logger):
        self.logger = logger
    def verify_locked_equal(self, original: Any, output: Any, lock_key: str = "scenarioOptions") -> bool:
        o = original.get(lock_key)
        n = output.get(lock_key)
        equal = (o == n)
        self.logger.debug(f"Locked field '{lock_key}' equal: {equal}")
        return equal
    def verify_schema(self, original: Any, output: Any) -> bool:
        s1 = deep_schema_signature(original)
        s2 = deep_schema_signature(output)
        ok = s1 == s2
        if not ok:
            self.logger.debug(f"Schema mismatch. Orig: {s1} Out: {s2}")
        return ok

# ------------------------------
# Helper functions
# ------------------------------
def collect_locked_paths(data: Any, lock_key="scenarioOptions") -> List[str]:
    locked = []
    if isinstance(data, dict) and lock_key in data.get("topicWizardData", {}):
        base = "/topicWizardData/" + lock_key
        locked.append(base)
        val = data["topicWizardData"][lock_key]
        if isinstance(val, list):
            for i in range(len(val)):
                locked.append(f"{base}/{i}")
    # allow additional user-specified locks from top-level 'lockedFields' array
    extra = data.get("lockedFields", [])
    for e in extra:
        # normalize to start with slash
        if not e.startswith("/"):
            e = "/" + e
        locked.append(e)
    return locked

def parse_target(input_json: Dict[str,Any], target_arg: str, logger: Logger) -> Tuple[str,str]:
    opts = input_json.get("topicWizardData", {}).get("scenarioOptions", [])
    try:
        idx = int(target_arg)
        if idx < 0 or idx >= len(opts):
            raise IndexError()
        logger.info(f"Using scenarioOptions[{idx}] as target scenario")
        return opts[idx], f"scenarioOptions[{idx}]"
    except Exception:
        logger.info("Using provided target as literal scenario string")
        return target_arg, "literal_target"

def find_current_selected(input_json: Dict[str,Any]) -> str:
    return input_json.get("topicWizardData", {}).get("selectedScenarioOption", "")

# ------------------------------
# Runner
# ------------------------------
def run(args):
    start_time = time.time()
    logger = Logger()
    logger.info("Loading input JSON...")
    inp = load_json(args.input)
    target_text, target_desc = parse_target(inp, args.target, logger)
    current_text = find_current_selected(inp)

    locked_paths = collect_locked_paths(inp, lock_key="scenarioOptions")
    logger.debug(f"Locked paths: {locked_paths}")

    # Choose generator
    changed_paths = []
    generated = None

    if args.use_llm:
        logger.info("LLM mode enabled.")
        if openai is None or not os.getenv("OPENAI_API_KEY"):
            logger.info("OpenAI library or API key not available — falling back to heuristic.")
        else:
            llm_gen = LLMGenerator(logger, model=args.openai_model)
            generated, changed_paths = llm_gen.recontextualize(inp, target_text, locked_paths)

    if generated is None:
        # fallback to heuristic
        logger.info("Using heuristic generator.")
        hg = HeuristicGenerator(logger)
        mapping = hg.build_replacements(current_text, target_text)
        if not mapping:
            logger.info("Heuristic mapping empty — expecting fewer changes.")
        generated, changed_paths = hg.recontextualize(inp, mapping, locked_paths)

    # Ensure selectedScenarioOption updated (this is permitted)
    generated.setdefault("topicWizardData", {})
    generated["topicWizardData"]["selectedScenarioOption"] = target_text

    ver = Verifier(logger)
    locked_ok = ver.verify_locked_equal(inp.get("topicWizardData", {}), generated.get("topicWizardData", {}), lock_key="scenarioOptions")
    schema_ok = ver.verify_schema(inp, generated)

    end_time = time.time()
    report = {
        "schema_fidelity": "PASS" if schema_ok else "FAIL",
        "locked_field_equality": "PASS" if locked_ok else "FAIL",
        "changed_field_paths": changed_paths,
        "runtime": {"start_time": start_time, "end_time": end_time, "elapsed_seconds": round(end_time - start_time, 3)},
        "notes": [f"Target: {target_desc}", f"LLM used: {bool(args.use_llm and openai and os.getenv('OPENAI_API_KEY'))}"]
    }

    save_json(args.output, generated)
    save_json(args.report, report)

    logger.info(f"Wrote output JSON to {args.output}")
    logger.info(f"Wrote validation report to {args.report}")
    print("=== SUMMARY ===")
    print(f"Schema fidelity: {report['schema_fidelity']}")
    print(f"Locked field equality: {report['locked_field_equality']}")
    print(f"Changed count: {len(changed_paths)}")
    print(f"Elapsed: {report['runtime']['elapsed_seconds']}s")
    print("================")

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--input", "-i", default="/app/input.json", help="Path to input JSON")
    p.add_argument("--target", "-t", required=True, help="Target scenario: index or text")
    p.add_argument("--output", "-o", default="/app/output.json", help="Path to output JSON")
    p.add_argument("--report", "-r", default="/app/validation_report.json", help="Path to validation report JSON")
    p.add_argument("--use-llm", action="store_true", help="Use OpenAI LLM for rewriting when available")
    p.add_argument("--openai-model", default="gpt-4o-mini", help="OpenAI model to use if --use-llm")
    args = p.parse_args()
    run(args)
