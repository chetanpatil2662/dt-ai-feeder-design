"""Give every table of the thesis a full grid (vertical and horizontal lines).

Rewrites tabularx / longtable / tabular environments in thesis/chapters/0[1-6]*,
90_appendix and thesis/generated/*.tex:
  * column spec: @{} removed, | between all columns and at both edges;
  * \\toprule, \\midrule, \\bottomrule -> \\hline, \\cmidrule -> \\cline;
  * \\hline after every body row;
  * \\multicolumn specs get matching | bars (except "continued" notes).
The script is idempotent. Run it after the generators that write thesis/generated/.
Front matter (abbreviations) and back matter (declaration) are not touched.
"""

from __future__ import annotations

import re
from pathlib import Path

T = Path(__file__).resolve().parent.parent / "thesis"
ENVS = ("tabularx", "longtable", "tabular")


def _group(s: str, i: int) -> int:
    """Index after the balanced {...} group starting at s[i] == '{'."""
    depth = 0
    for j in range(i, len(s)):
        if s[j] == "{":
            depth += 1
        elif s[j] == "}":
            depth -= 1
            if depth == 0:
                return j + 1
    raise ValueError("unbalanced")


def columns(spec: str) -> list[str]:
    toks, i = [], 0
    while i < len(spec):
        c = spec[i]
        if c in " |":
            i += 1
            continue
        if c == "@":  # @{...} -> dropped
            i = _group(spec, i + 1)
            continue
        start = i
        if c == ">":
            i = _group(spec, i + 1)
        i += 1  # column letter
        while i < len(spec) and spec[i] == "{":
            i = _group(spec, i)
        toks.append(spec[start:i])
    return toks


def gridspec(spec: str) -> str:
    return "|" + "|".join(columns(spec)) + "|"


RULE = re.compile(r"\\(toprule|midrule|bottomrule)(\[[^\]]*\])?")
CMID = re.compile(r"\\cmidrule(\([a-z]*\))?\{([^}]*)\}")
NEXTRULE = re.compile(r"^\s*(\\hline|\\cline|\\toprule|\\midrule|\\bottomrule|\\cmidrule|\\end\{)")


def grid_body(body: str) -> str:
    body = RULE.sub(r"\\hline", body)
    body = CMID.sub(lambda m: r"\cline{" + m.group(2) + "}", body)
    lines = body.split("\n")
    out = []
    for k, ln in enumerate(lines):
        nxt = next((x for x in lines[k + 1 :] if x.strip()), "")
        if (
            re.search(r"\\\\(\[[^\]]*\])?\s*$", ln)
            and "\\caption" not in ln
            and "continued" not in ln
            and not ln.rstrip().endswith("\\hline")
            and not NEXTRULE.match(nxt)
        ):
            ln = ln.rstrip() + " \\hline"
        out.append(ln)
    body = "\n".join(out)
    body = re.sub(r"(\\hline\s*){2,}", r"\\hline\n", body)

    def mc(m: re.Match) -> str:
        n, sp, rest = m.group(1), m.group(2), m.group(3)
        eol = m.string.find("\n", m.end())
        if "continued" in m.string[m.end() : eol if eol > 0 else None]:
            return m.group(0)
        core = "".join(columns(sp)) or "c"
        line_start = m.string.rfind("\n", 0, m.start())
        before = m.string[line_start + 1 : m.start()]
        lead = "|" if not before.strip() or before.strip().endswith("\\hline") else ""
        return rf"\multicolumn{{{n}}}{{{lead}{core}|}}{rest}"

    body = re.sub(r"\\multicolumn\{(\d+)\}\{([^{}]*(?:\{[^{}]*\}[^{}]*)*)\}(\{)", mc, body)
    return body


def process(text: str) -> str:
    out, pos = [], 0
    pat = re.compile(r"\\begin\{(" + "|".join(ENVS) + r")\}")
    while True:
        m = pat.search(text, pos)
        if not m:
            out.append(text[pos:])
            return "".join(out)
        env = m.group(1)
        i = m.end()
        if env == "tabularx":
            i = _group(text, i)  # width
        while text[i] == "[":
            i = text.index("]", i) + 1
        j = _group(text, i)
        spec = text[i + 1 : j - 1]
        end = text.index(r"\end{" + env + "}", j)
        out.append(text[pos:i] + "{" + gridspec(spec) + "}" + grid_body(text[j:end]))
        pos = end


def main() -> None:
    files = (
        sorted(T.glob("chapters/0[1-6]*.tex"))
        + [T / "chapters/90_appendix.tex"]
        + sorted(T.glob("generated/*.tex"))
    )
    n = 0
    for f in files:
        if not f.exists():  # thesis sources are not part of the code repository
            continue
        s = f.read_text(encoding="utf-8")
        new = process(s)
        if new != s:
            f.write_text(new, encoding="utf-8")
            n += 1
    print(f"grid_tables: {n} files updated")


if __name__ == "__main__":
    main()
