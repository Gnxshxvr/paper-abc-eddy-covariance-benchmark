"""Self-check script: word 8-gram overlap between Paper ABC prose and the 3 old manuscripts."""
import glob
import os
import re

PAPER_ABC_DIR = os.path.dirname(os.path.abspath(__file__))

OLD_MANUSCRIPTS = {
    "DOUBLE_COLUMN_JOURNAL_PAPER": sorted(
        ["DOUBLE_COLUMN_JOURNAL_PAPER/main.tex"] + glob.glob("DOUBLE_COLUMN_JOURNAL_PAPER/sections/*.tex")
    ),
    "FINAL_MANUSCRIPT_DRAFT": [
        "FINAL_MANUSCRIPT_DRAFT/MANUSCRIPT_FINAL.tex",
        "FINAL_MANUSCRIPT_DRAFT/MANUSCRIPT_FINAL.md",
    ],
    "FINAL_MANUSCRIPT_DRAFT_V2": [
        "FINAL_MANUSCRIPT_DRAFT_V2/MANUSCRIPT_FINAL.tex",
        "FINAL_MANUSCRIPT_DRAFT_V2/MANUSCRIPT_FINAL.md",
    ],
}


def strip_braced_cmd(text, cmd):
    """Removes \\cmd{...} handling nested braces."""
    out = []
    i = 0
    needle = "\\" + cmd + "{"
    n = len(text)
    while i < n:
        if text.startswith(needle, i):
            j = i + len(needle)
            depth = 1
            while j < n and depth > 0:
                if text[j] == "{":
                    depth += 1
                elif text[j] == "}":
                    depth -= 1
                j += 1
            i = j
        else:
            out.append(text[i])
            i += 1
    return "".join(out)


def extract_prose_words(raw_text, base_dir=None, expand_inputs=False):
    # Remove comments
    lines = []
    for line in raw_text.splitlines():
        idx = line.find("%")
        if idx != -1 and (idx == 0 or line[idx - 1] != "\\"):
            line = line[:idx]
        lines.append(line)
    txt = "\n".join(lines)

    # Expand \input{sections/...} if requested (ignore tables/)
    if expand_inputs and base_dir:
        def repl(m):
            rel = m.group(1)
            if not rel.endswith(".tex"):
                rel += ".tex"
            if "tables/" in rel or rel.startswith("tables"):
                return ""
            fp = os.path.join(base_dir, rel)
            if os.path.exists(fp):
                with open(fp, "r", encoding="utf-8", errors="replace") as f:
                    return "\n" + f.read() + "\n"
            return ""
        txt = re.sub(r"\\input\{([^}]+)\}", repl, txt)

    # Cut preamble and bibliography
    if "\\begin{document}" in txt:
        txt = txt.split("\\begin{document}", 1)[1]
    if "\\bibliography" in txt:
        txt = txt.split("\\bibliography", 1)[0]
    if "\\begin{thebibliography}" in txt:
        txt = txt.split("\\begin{thebibliography}", 1)[0]

    # Remove tables, figures, equations, align, display math, inline math
    for env in ["table*", "table", "figure*", "figure", "equation*", "equation", "align*", "align", "tabular*", "tabular"]:
        txt = re.sub(rf"\\begin\{{{re.escape(env)}\}}.*?\\end\{{{re.escape(env)}\}}", " ", txt, flags=re.DOTALL)
    txt = re.sub(r"\\\[.*?\\\]", " ", txt, flags=re.DOTALL)
    txt = re.sub(r"\$\$.*?\$\$", " ", txt, flags=re.DOTALL)
    txt = re.sub(r"\$[^$\n]+\$", " ", txt)

    # Remove captions, citations, refs, labels, bibliography commands, markdown tables
    for cmd in ["caption", "cite", "citep", "citet", "ref", "eqref", "label", "input", "bibliographystyle", "bibliography", "title", "author", "IEEEPARstart", "texttt", "textbf", "emph"]:
        if cmd in ("title", "author", "IEEEPARstart", "texttt", "textbf", "emph"):
            # keep inner text of formatting macros, only drop non-prose macros
            continue
        txt = strip_braced_cmd(txt, cmd)

    # Strip markdown table lines for .md reference files
    txt = "\n".join(l for l in txt.splitlines() if not l.strip().startswith("|"))
    # Remove remaining LaTeX commands
    txt = re.sub(r"\\[a-zA-Z]+\*?(?:\[[^\]]*\])?", " ", txt)
    words = re.findall(r"[a-z0-9]+", txt.lower())
    return words


def find_shared_passages(abc_words, old_words, n=8):
    if len(abc_words) < n or len(old_words) < n:
        return 0.0, 0, 0, []
    old_ngrams = {tuple(old_words[i : i + n]) for i in range(len(old_words) - n + 1)}
    abc_ngrams = [tuple(abc_words[i : i + n]) for i in range(len(abc_words) - n + 1)]
    hits = [i for i, ng in enumerate(abc_ngrams) if ng in old_ngrams]
    pct = (len(hits) / len(abc_ngrams)) * 100.0 if abc_ngrams else 0.0

    # Merge contiguous hit windows to compute longest shared passages
    passages = []
    if hits:
        start = hits[0]
        prev = hits[0]
        for h in hits[1:]:
            if h <= prev + 1:
                prev = h
            else:
                passages.append((prev + n - start, " ".join(abc_words[start : prev + n])))
                start = prev = h
        passages.append((prev + n - start, " ".join(abc_words[start : prev + n])))
    passages.sort(key=lambda x: -x[0])
    return pct, len(hits), len(abc_ngrams), passages


def main():
    main_path = os.path.join(PAPER_ABC_DIR, "main.tex")
    with open(main_path, "r", encoding="utf-8") as f:
        abc_raw = f.read()
    abc_words = extract_prose_words(abc_raw, base_dir=PAPER_ABC_DIR, expand_inputs=True)

    lines = [
        "# Paper ABC 8-Gram Overlap Report",
        "",
        f"- **Paper ABC prose word count:** {len(abc_words)}",
        f"- **Total Paper ABC word 8-grams:** {max(0, len(abc_words) - 7)}",
        "",
        "| Old Manuscript | Matched 8-grams | Total 8-grams | Overlap (%) | Passages > 8 words |",
        "| :--- | ---: | ---: | ---: | ---: |",
    ]

    all_passages = []
    for name, files in OLD_MANUSCRIPTS.items():
        old_words = []
        for fp in files:
            if os.path.exists(fp):
                with open(fp, "r", encoding="utf-8", errors="replace") as f:
                    old_words.extend(extract_prose_words(f.read(), base_dir=os.path.dirname(fp), expand_inputs=False))
        pct, hits, total, passages = find_shared_passages(abc_words, old_words, n=8)
        gt8 = sum(1 for L, _ in passages if L > 8)
        lines.append(f"| `{name}` | {hits} | {total} | {pct:.3f}% | {gt8} |")
        for L, ptxt in passages:
            all_passages.append((L, name, ptxt))

    all_passages.sort(key=lambda x: -x[0])
    lines.extend(["", "## Top 20 Longest Shared Passages", ""])
    if not all_passages:
        lines.append("_None (0 shared 8-grams found across all three old manuscripts)._")
    else:
        for idx, (L, src, ptxt) in enumerate(all_passages[:20], 1):
            lines.append(f"{idx}. **({L} words, `{src}`):** \"{ptxt}\"")

    out_md = os.path.join(PAPER_ABC_DIR, "OVERLAP_REPORT.md")
    with open(out_md, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    print("\n".join(lines))


if __name__ == "__main__":
    main()
