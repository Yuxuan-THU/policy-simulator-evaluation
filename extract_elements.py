"""Step 1: decompose each reference article into normative elements (the rubric).

Only the reference text is shown to the model. The output is frozen in
outputs/elements.json and reused unchanged by every judge run.
"""
import json
from concurrent.futures import ThreadPoolExecutor

from common import CONFIG, ROOT, chat, fill, load_json, load_prompt

OUT = ROOT / "outputs" / "elements.json"


def main():
    if OUT.exists():
        raise SystemExit(f"{OUT} already exists; the rubric is frozen.")
    reference = load_json(CONFIG["reference"])
    system, user = load_prompt("extract_elements.txt")

    def run(article):
        prompt = fill(user, article_no=article["no"], article_text=article["text"])
        result = chat(CONFIG["extractor"], system, prompt)
        return {"no": article["no"], "elements": result["parsed"]["elements"], "call": {k: v for k, v in result.items() if k != "parsed"}}

    with ThreadPoolExecutor(8) as pool:
        records = list(pool.map(run, reference))
    OUT.write_text(json.dumps(records, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{sum(len(r['elements']) for r in records)} elements from {len(records)} articles -> {OUT}")


if __name__ == "__main__":
    main()
