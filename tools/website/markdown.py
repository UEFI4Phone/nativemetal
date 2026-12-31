# SPDX-License-Identifier: BSD-2-Clause-Patent
"""Turns CONTRIBUTING.md into HTML. Knows what that file uses: headings, paragraphs, lists, code, links and bold."""
import html
import re


def anchor(title):
    """The same name that GitHub gives a heading."""
    return re.sub(r"[^\w\- ]", "", title.lower()).replace(" ", "-")


def inline(text):
    parts = re.split(r"(`[^`]+`)", text)
    for i, part in enumerate(parts):
        if part.startswith("`") and len(part) > 2:
            parts[i] = "<code>%s</code>" % html.escape(part[1:-1])
            continue
        part = html.escape(part, quote=False)
        part = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", part)
        parts[i] = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", r'<a href="\2">\1</a>', part)
    joined = "".join(parts)
    # Bold text may hold code, which the split above took apart.
    return re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", joined)


def convert(text):
    # Code blocks may hold empty lines, so take them out first.
    out, codes = [], []

    def keep(match):
        codes.append(match.group(2))
        return "\0%d\0" % (len(codes) - 1)

    text = re.sub(r"```(\w*)\n(.*?)\n```", keep, text, flags=re.S)
    for block in re.split(r"\n{2,}", text.strip()):
        heading = re.fullmatch(r"(#+) (.+)", block)
        code = re.fullmatch(r"\0(\d+)\0", block)
        if heading:
            level = len(heading.group(1))
            out.append('<h%d id="%s">%s</h%d>' % (level, anchor(heading.group(2)), inline(heading.group(2)), level))
        elif code:
            out.append("<pre><code>%s</code></pre>" % html.escape(codes[int(code.group(1))]))
        elif re.match(r"(- |\d+\. )", block):
            tag = "ul" if block.startswith("- ") else "ol"
            items = re.split(r"\n(?=- |\d+\. )", block)
            out.append("<%s>%s</%s>" % (tag, "".join(
                "<li>%s</li>" % inline(re.sub(r"^(- |\d+\. )", "", item)) for item in items), tag))
        else:
            out.append("<p>%s</p>" % inline(block))
    return "\n".join(out)
