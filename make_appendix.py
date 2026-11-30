"""Step 4: render appendix tables (LaTeX) directly from the evaluation outputs into tables/.

Every number in the appendix tables comes from outputs/results.json and
outputs/element_scores.json; nothing is typed by hand.
"""
import json

from common import CONFIG, ROOT, load_json, load_prompt

TEX = ROOT / "tables"
NAMES = {"sim": "模拟终稿", "draft": "征求意见稿", "deepsyn": "深度合成规定"}


def esc(text):
    table = {"\\": r"\textbackslash{}", "{": r"\{", "}": r"\}", "_": r"\_", "#": r"\#",
             "%": r"\%", "&": r"\&", "$": r"\$", "^": r"\^{}", "~": r"\~{}"}
    return "".join(table.get(ch, ch) for ch in text)


def write(name, body):
    (TEX / name).write_text(body.rstrip() + "\n", encoding="utf-8")


def longtable(spec, header, rows, caption):
    head = " & ".join(header) + r" \\" + "\n\\hline\n"
    n = len(header)
    out = [r"\begin{longtable}{@{}" + spec + "@{}}", r"\hline", head + r"\endfirsthead",
           rf"\multicolumn{{{n}}}{{c}}{{{caption}（续）}} \\", r"\hline", head + r"\endhead",
           r"\hline", rf"\multicolumn{{{n}}}{{r}}{{（下页续）}} \\", r"\endfoot", r"\hline", r"\endlastfoot"]
    out += [" & ".join(r) + r" \\" + "\n\\hline" for r in rows]
    out.append(r"\end{longtable}")
    return "\n".join(out)


def col(width, align="raggedright"):
    return rf">{{\{align}\arraybackslash}}p{{{width}}}"


def main():
    R = load_json("outputs/results.json")
    reference = load_json(CONFIG["reference"])
    sim = {a["no"]: a["text"] for a in load_json("data/sim.json")}
    elements = load_json("outputs/elements.json")
    escores = {(e["comparison"], e["ref_no"], e["id"]): e["mean_score"] for e in load_json("outputs/element_scores.json")}
    judges = list(CONFIG["judges"])

    # A. summary of text-level indices and article scores
    rows = []
    def line(label, fn, fmt="{:.3f}"):
        rows.append([label] + [fmt.format(fn(R[c])) for c in CONFIG["comparisons"]])
    line("语义相似度", lambda r: r["indices"]["semantic"])
    line("议题覆盖度", lambda r: r["indices"]["coverage"])
    line("结构相似度", lambda r: r["indices"]["structure"])
    line("词汇重合度", lambda r: r["indices"]["lexical"])
    line(r"\textbf{综合相似度}", lambda r: r["composite"])
    line("条款平均分（双评委）", lambda r: r["mean_article_score"], "{:.1f}")
    line("　评委J1平均分", lambda r: r["mean_article_score_by_judge"]["J1"], "{:.1f}")
    line("　评委J2平均分", lambda r: r["mean_article_score_by_judge"]["J2"], "{:.1f}")
    line("要素平均体现率", lambda r: r["element_coverage_rate"], "{:.3f}")
    for b in ["一致", "部分一致", "差异较大"]:
        line(f"判定为“{b}”的条数", lambda r, b=b: r["bands"].get(b, 0), "{}")
    line("评委间ICC(A,1)", lambda r: r["inter_judge"]["icc_a1"])
    line("评委间Pearson相关", lambda r: r["inter_judge"]["pearson_r"])
    line("评委间判定档位一致率", lambda r: r["inter_judge"]["band_agreement"])
    line("重复评分平均标准差", lambda r: r["mean_within_article_sd"], "{:.2f}")
    body = [r"\begin{longtable}{@{}" + col(".40\\linewidth") + col(".18\\linewidth", "centering") * 3 + "@{}}",
            r"\hline", "指标 & " + " & ".join(NAMES[c] for c in CONFIG["comparisons"]) + r" \\", r"\hline"]
    body += [" & ".join(r) + r" \\" for r in rows]
    body += [r"\hline", r"\end{longtable}"]
    write("app-summary.tex", "\n".join(body))

    # B. per-article comparison with the simulated final draft
    rows = []
    for ref, art in zip(reference, R["sim"]["articles"]):
        if art["primary_match"]:
            right = art["primary_match"] + "　" + esc(sim[art["primary_match"]])
        else:
            right = "（多数评分中评委未找到对应条款）"
        if art["other_matches"]:
            right += r"\newline\textit{另涉及：" + "、".join(art["other_matches"]) + "}"
        left = ref["no"] + "　" + esc(ref["text"]).replace("\n", " ")
        judge_text = "/".join(f"{art['by_judge'][j]:.0f}" for j in judges)
        score = rf"{art['score']:.1f}\newline ±{art['sd']:.1f}\newline （{judge_text}）"
        rows.append([left, right, score, art["band"]])
    spec = col(".36\\linewidth") + col(".36\\linewidth") + col(".12\\linewidth", "centering") + col(r"\dimexpr.16\linewidth-24bp\relax", "centering")
    write("app-articles.tex", longtable(spec, ["真实政策文本（2023年）", "模拟终稿主要对应条款", "评分", "判定"], rows, "真实政策文本与模拟终稿逐条对照"))

    # C. article-specific rubric: normative elements and their mean scores
    rows = []
    for rec in elements:
        for k, e in enumerate(rec["elements"]):
            rows.append([rec["no"] if k == 0 else "", e["id"], e["type"], esc(e["content"])] +
                        [f"{escores[(c, rec['no'], e['id'])]:.2f}" for c in CONFIG["comparisons"]])
    spec = (col(".10\\linewidth") + col(".05\\linewidth", "centering") + col(".12\\linewidth", "centering") +
            col(".43\\linewidth") + col(r"\dimexpr.10\linewidth-14bp\relax", "centering") * 3)
    write("app-elements.tex", longtable(spec, ["真实条款", "编号", "类型", "规范要素", r"模拟\newline 终稿", r"征求\newline 意见稿", r"深度\newline 合成"], rows, "真实条款规范要素与要素得分"))

    # D. simulated articles that are no article's primary match
    primary = {a["primary_match"] for a in R["sim"]["articles"]}
    out = []
    for no, text in sim.items():
        if no in primary:
            continue
        cited = [a["ref_no"] for a in R["sim"]["articles"] if no in a["other_matches"]]
        note = (f"未作为任何真实条款的主要对应条文；评委在评定真实文本{'、'.join(cited)}时将其列为辅助依据。"
                if cited else "未作为任何真实条款的主要对应条文，也未被评委列为辅助依据，属模拟终稿新增内容。")
        out.append(rf"\subsubsection*{{{no}}}" + "\n\n" + esc(text) + "\n\n" + r"\noindent\textbf{说明：}" + note + "\n")
    write("app-remaining.tex", "\n".join(out))

    # E. prompts, verbatim
    for name in ["extract_elements.txt", "judge.txt"]:
        system, user = load_prompt(name)
        lines = [r"\noindent\textbf{［系统消息］}\par", esc(system) + r"\par", r"\noindent\textbf{［用户消息］}\par"]
        lines += [(esc(l) if l.strip() else r"\vspace{3bp}") + r"\par" for l in user.splitlines()]
        write("app-prompt-" + name.replace(".txt", ".tex").replace("_", "-"), "\n".join(lines))
    print("written to", TEX)


if __name__ == "__main__":
    main()
