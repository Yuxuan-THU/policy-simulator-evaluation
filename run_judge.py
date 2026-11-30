"""Step 2: LLM-as-judge scoring of every reference article against each comparison text.

Each (comparison, judge, replicate, article) call is appended to
outputs/judgments.jsonl with its full prompt hash and raw response; finished
calls are skipped on rerun so an interrupted run can resume.
"""
import hashlib
import json
import sys
import threading
from concurrent.futures import ThreadPoolExecutor

from common import CONFIG, ROOT, chat, fill, format_articles, load_json, load_prompt

OUT = ROOT / "outputs" / "judgments.jsonl"
LOCK = threading.Lock()


def main(comparisons):
    reference = load_json(CONFIG["reference"])
    elements = {r["no"]: r["elements"] for r in load_json("outputs/elements.json")}
    system, user = load_prompt("judge.txt")
    done = set()
    if OUT.exists():
        for line in OUT.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            done.add((r["comparison"], r["judge"], r["replicate"], r["ref_no"]))

    jobs = []
    for comp in comparisons:
        compare = load_json(CONFIG["comparisons"][comp])
        compare_text = format_articles(compare)
        for judge in CONFIG["judges"]:
            for rep in range(1, CONFIG["replicates"] + 1):
                for art in reference:
                    if (comp, judge, rep, art["no"]) in done:
                        continue
                    element_list = "\n".join(f"{e['id']}（{e['type']}）{e['content']}" for e in elements[art["no"]])
                    prompt = fill(user, n_compare=len(compare), ref_no=art["no"], ref_text=art["text"],
                                  element_list=element_list, compare_text=compare_text)
                    jobs.append((comp, judge, rep, art["no"], prompt))
    print(f"{len(jobs)} calls to run")

    def run(job):
        comp, judge, rep, ref_no, prompt = job
        result = chat(judge, system, prompt)
        record = {"comparison": comp, "judge": judge, "replicate": rep, "ref_no": ref_no,
                  "prompt_sha256": hashlib.sha256((system + "\n" + prompt).encode("utf-8")).hexdigest(),
                  **result}
        with LOCK:
            with OUT.open("a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
            print(comp, judge, rep, ref_no, "ok", flush=True)

    with ThreadPoolExecutor(12) as pool:
        list(pool.map(run, jobs))


if __name__ == "__main__":
    main(sys.argv[1:] or list(CONFIG["comparisons"]))
