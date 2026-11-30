"""Step 3: aggregate judgments and compute deterministic text metrics.

All formulas are fixed in config.json and documented in the paper appendix:
  article score  S = 100 * (0.6 * sum(e_k)/(2K) + 0.2 * D/4 + 0.2 * T/4)
  semantic       F1 of greedy max-cosine matching between article embeddings
  coverage       share of reference articles with mean element coverage >= 0.5
  structure      (Kendall tau_b(reference order, primary-match order) + 1) / 2
  lexical        Jaccard index of character-bigram sets
  composite      equal-weight mean of the four indices
"""
import csv
import json
import re
from collections import Counter, defaultdict

import numpy as np
from scipy.stats import kendalltau, pearsonr

from common import CONFIG, ROOT, embed, load_json

W = CONFIG["article_score_weights"]
PUNCT = re.compile(r"[\s，。、；：？！“”‘’（）《》〈〉【】—…·,.;:?!()\"'\[\]<>-]")
ARTICLE_NO = re.compile(r"第[一二三四五六七八九十百]+条")


def band(score):
    return next(label for cutoff, label in CONFIG["bands"] if score >= cutoff)


def normalize_no(no):
    """Judges sometimes write '第8条' instead of '第八条'; map Arabic numerals to Chinese."""
    m = re.fullmatch(r"第(\d+)条", no.strip())
    if not m:
        return no.strip()
    n, digits = int(m.group(1)), "一二三四五六七八九"
    tens, ones = divmod(n, 10)
    return "第" + ("" if tens == 0 else ("十" if tens == 1 else digits[tens - 1] + "十")) + (digits[ones - 1] if ones else "") + "条"


def article_index(no, articles):
    return next((i for i, a in enumerate(articles) if a["no"] == no), None)


def score_call(parsed, elements):
    given = {e.get("id"): e for e in parsed.get("elements", [])}
    scores, problems = [], []
    for e in elements:
        s = given.get(e["id"], {}).get("score")
        if s not in (0, 1, 2):
            problems.append(f"{e['id']} score={s!r}")
            s = 0
        scores.append(s)
    d = min(max(int(parsed.get("direction", 0)), 0), 4)
    t = min(max(int(parsed.get("instrument", 0)), 0), 4)
    coverage = sum(scores) / (2 * len(scores))
    total = 100 * (W["elements"] * coverage + W["direction"] * d / 4 + W["instrument"] * t / 4)
    return {"element_scores": scores, "coverage": coverage, "direction": d, "instrument": t,
            "score": total, "matched": [normalize_no(m) for m in parsed.get("matched_articles", [])], "problems": problems}


def icc_a1(x):
    """ICC(A,1): two-way random effects, absolute agreement, single rater (McGraw & Wong 1996)."""
    n, k = x.shape
    grand = x.mean()
    msr = k * ((x.mean(axis=1) - grand) ** 2).sum() / (n - 1)
    msc = n * ((x.mean(axis=0) - grand) ** 2).sum() / (k - 1)
    sse = ((x - x.mean(axis=1, keepdims=True) - x.mean(axis=0, keepdims=True) + grand) ** 2).sum()
    mse = sse / ((n - 1) * (k - 1))
    return (msr - mse) / (msr + (k - 1) * mse + k * (msc - mse) / n)


def bigrams(articles):
    grams = set()
    for a in articles:
        text = PUNCT.sub("", ARTICLE_NO.sub("", a["text"]))
        grams.update(text[i:i + 2] for i in range(len(text) - 1))
    return grams


def embeddings(name, articles, cache):
    if name not in cache:
        cache[name] = embed([a["text"] for a in articles])
    v = np.array(cache[name])
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def main():
    reference = load_json(CONFIG["reference"])
    elements = {r["no"]: r["elements"] for r in load_json("outputs/elements.json")}
    calls = [json.loads(l) for l in (ROOT / "outputs" / "judgments.jsonl").read_text(encoding="utf-8").splitlines()]
    cache_path = ROOT / "outputs" / "embeddings.json"
    cache = json.loads(cache_path.read_text(encoding="utf-8")) if cache_path.exists() else {}
    ref_vec = embeddings("reference", reference, cache)
    ref_grams = bigrams(reference)

    results, rows, element_rows, problems = {}, [], [], []
    for comp, path in CONFIG["comparisons"].items():
        compare = load_json(path)
        runs = defaultdict(list)
        for c in calls:
            if c["comparison"] == comp:
                r = score_call(c["parsed"], elements[c["ref_no"]])
                r.update(judge=c["judge"], replicate=c["replicate"])
                problems += [f"{comp}/{c['judge']}/{c['replicate']}/{c['ref_no']}: {p}" for p in r["problems"]]
                runs[c["ref_no"]].append(r)
        expected = len(CONFIG["judges"]) * CONFIG["replicates"]
        missing = [a["no"] for a in reference if len(runs[a["no"]]) != expected]
        if missing:
            raise SystemExit(f"{comp}: incomplete runs for {missing}")

        per_article = []
        for art in reference:
            rs = runs[art["no"]]
            scores = np.array([r["score"] for r in rs])
            firsts = Counter(r["matched"][0] if r["matched"] else None for r in rs)
            primary = sorted(firsts.items(), key=lambda kv: (-kv[1], kv[0] is None,
                                                            article_index(kv[0], compare) or 0))[0][0]
            all_matched = Counter(m for r in rs for m in r["matched"])
            item = {
                "ref_no": art["no"],
                "score": float(scores.mean()),
                "sd": float(scores.std(ddof=1)),
                "by_judge": {j: float(np.mean([r["score"] for r in rs if r["judge"] == j])) for j in CONFIG["judges"]},
                "coverage": float(np.mean([r["coverage"] for r in rs])),
                "direction": float(np.mean([r["direction"] for r in rs])),
                "instrument": float(np.mean([r["instrument"] for r in rs])),
                "primary_match": primary,
                "primary_match_votes": firsts[primary],
                "other_matches": [m for m, _ in all_matched.most_common() if m != primary and all_matched[m] * 2 >= expected],
            }
            item["band"] = band(item["score"])
            per_article.append(item)
            rows.append({"comparison": comp, **{k: v for k, v in item.items() if k != "by_judge"},
                         **{f"score_{j}": v for j, v in item["by_judge"].items()}})
            for k, e in enumerate(elements[art["no"]]):
                element_rows.append({"comparison": comp, "ref_no": art["no"], "id": e["id"],
                                     "mean_score": float(np.mean([r["element_scores"][k] for r in rs]))})

        cmp_vec = embeddings(comp, compare, cache)
        sim = ref_vec @ cmp_vec.T
        recall, precision = sim.max(axis=1).mean(), sim.max(axis=0).mean()
        semantic = 2 * precision * recall / (precision + recall)
        coverage = np.mean([a["coverage"] >= CONFIG["coverage_threshold"] for a in per_article])
        pairs = [(i, article_index(a["primary_match"], compare)) for i, a in enumerate(per_article) if a["primary_match"]]
        tau = kendalltau([p[0] for p in pairs], [p[1] for p in pairs]).statistic
        structure = (tau + 1) / 2
        cmp_grams = bigrams(compare)
        lexical = len(ref_grams & cmp_grams) / len(ref_grams | cmp_grams)
        weights = CONFIG["composite_weights"]
        indices = {"semantic": semantic, "coverage": coverage, "structure": structure, "lexical": lexical}

        judge_means = np.array([[a["by_judge"][j] for j in CONFIG["judges"]] for a in per_article])
        j1, j2 = judge_means[:, 0], judge_means[:, 1]
        results[comp] = {
            "n_reference": len(reference), "n_compare": len(compare),
            "indices": {k: float(v) for k, v in indices.items()},
            "composite": float(sum(weights[k] * indices[k] for k in indices)),
            "semantic_detail": {"precision": float(precision), "recall": float(recall)},
            "structure_detail": {"tau_b": float(tau), "matched_articles": len(pairs)},
            "mean_article_score": float(np.mean([a["score"] for a in per_article])),
            "mean_article_score_by_judge": {j: float(judge_means[:, i].mean()) for i, j in enumerate(CONFIG["judges"])},
            "element_coverage_rate": float(np.mean([a["coverage"] for a in per_article])),
            "bands": dict(Counter(a["band"] for a in per_article)),
            "inter_judge": {
                "pearson_r": float(pearsonr(j1, j2).statistic),
                "icc_a1": float(icc_a1(judge_means)),
                "mean_abs_diff": float(np.abs(j1 - j2).mean()),
                "band_agreement": float(np.mean([band(a) == band(b) for a, b in zip(j1, j2)])),
            },
            "mean_within_article_sd": float(np.mean([a["sd"] for a in per_article])),
            "articles": per_article,
        }

    pooled = np.array([[r[f"score_{j}"] for j in CONFIG["judges"]] for r in rows])
    results["pooled_inter_judge"] = {
        "n": len(pooled),
        "pearson_r": float(pearsonr(pooled[:, 0], pooled[:, 1]).statistic),
        "icc_a1": float(icc_a1(pooled)),
        "mean_abs_diff": float(np.abs(pooled[:, 0] - pooled[:, 1]).mean()),
    }
    results["validation_problems"] = problems

    # Paired bootstrap over reference articles: is the simulated draft closer to the
    # final text than each benchmark? Resampling seed fixed for reproducibility.
    rng = np.random.default_rng(20261129)
    sim_scores = np.array([a["score"] for a in results["sim"]["articles"]])
    idx = rng.integers(0, len(sim_scores), size=(10000, len(sim_scores)))
    results["paired_bootstrap"] = {}
    for comp in CONFIG["comparisons"]:
        if comp == "sim":
            continue
        diff = sim_scores - np.array([a["score"] for a in results[comp]["articles"]])
        boots = diff[idx].mean(axis=1)
        results["paired_bootstrap"][f"sim_minus_{comp}"] = {
            "mean_diff": float(diff.mean()),
            "ci95": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
            "resamples": 10000, "seed": 20261129,
        }

    cache_path.write_text(json.dumps(cache), encoding="utf-8")
    (ROOT / "outputs" / "results.json").write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")
    (ROOT / "outputs" / "element_scores.json").write_text(json.dumps(element_rows, ensure_ascii=False, indent=1), encoding="utf-8")
    with (ROOT / "outputs" / "article_scores.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows({k: (json.dumps(v, ensure_ascii=False) if isinstance(v, list) else v) for k, v in r.items()} for r in rows)

    for comp in CONFIG["comparisons"]:
        r = results[comp]
        print(comp, {k: round(v, 3) for k, v in r["indices"].items()}, "composite", round(r["composite"], 3),
              "mean score", round(r["mean_article_score"], 1), r["bands"], r["inter_judge"])
    print("pooled", results["pooled_inter_judge"])
    print("problems", len(problems))


if __name__ == "__main__":
    main()
