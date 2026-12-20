""" Scores the model's answers against the gold standard answers using a judge model.

Run 'python scripts/rag.py eval' first to generate results.json, then run 'python scripts/eval.py' to evaluate.
"""

import json
import textwrap 

from llm import chat

RESULTS_FILE = "results.json"

JUDGE_MODEL = "hf.co/unsloth/Llama-3.2-1B-Instruct-GGUF:UD-Q4_K_XL"
JUDGE_SCHEMA = {"type": "integer", "minimum": 0, "maximum": 1}

def build_prompt(question: str, model_answer: str, gold_answer: str) -> str:
    return textwrap.dedent(f"""\
        You are a judge tasked with evaluating the quality of answers provided by a model.
 
        Question:
        {question}
 
        Model answer:
        {model_answer}
 
        Gold standard answer:
        {gold_answer}
 
        Determine whether the model correctly answers the question or not.
        Use the gold standard answer as a reference for correctness.
 
        Return exactly one of the following:
        0 - Incorrect
        1 - Correct
        """)

def save(results: list[dict]) -> None:
    with open(RESULTS_FILE, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=4, ensure_ascii=False)

def eval_results() -> None:
    print(f"Starting assessment...\nJudge model: {JUDGE_MODEL}")
 
    with open(RESULTS_FILE, "r", encoding="utf-8") as f:
        results = json.load(f)
 
    for i, entry in enumerate(results, start=1):
        if "judge_score" in entry:
            print(f"Skipping {i}/{len(results)} (already judged)")
            continue
 
        print(f"Evaluating {i}/{len(results)}")
 
        prompt = build_prompt(entry["question"], entry["model_answer"], entry["gold_answer"])
        reply = chat(JUDGE_MODEL, prompt, schema=JUDGE_SCHEMA, options={"temperature": 0})
        entry["judge_score"] = int(reply)
 
        save(results)  # keep progress after every question
 
    scores = [e["judge_score"] for e in results if "judge_score" in e]
    if scores:
        print(f"\nJudge accuracy: {sum(scores) / len(scores):.1%} ({len(scores)} questions)")
    print("Evaluation complete!")

           
def main() -> None:
    eval_results()
    
if __name__ == "__main__":
    main()
