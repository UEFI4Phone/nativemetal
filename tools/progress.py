#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-2-Clause-Patent
"""Counts what the driver implements and writes progress.json, progress.html and support.html.

    python3 tools/progress.py [output folder, default docs] [--check]

Two counts, neither typed by hand:

* Metal features (Apple2 to Apple7 of Apple's feature table). tools/progress/features.json gives each feature a state
  and the evidence for it. The evidence is looked up in the source every time; a state whose evidence is gone stops
  the script, so the page cannot keep a claim that the code no longer backs.
* Metal methods. tools/progress/metal-api.json lists the instance methods of Metal's public protocols; the script
  finds each one in the Objective-C source and tells a written method from a placeholder.

The page of supported GPUs comes from tools/progress/chips.json. The script asks the driver's own list which models it
accepts and stops when chips.json says something else.

--check writes nothing and fails when the files in the output folder are out of date.
"""
import html
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OBJC = ROOT / "objc" / "NativeAdrenoMetalV2"
DATA = ROOT / "tools" / "progress"

# state: (English, Chinese, counts as implemented)
FEATURE_STATES = {
    "tested": ("Has a test", "有测试", True),
    "code": ("Code, no test of its own", "有代码，没有单独测试", True),
    "partial": ("Partly", "部分可用", False),
    "missing": ("Missing", "没有", False),
    "unknown": ("Not checked", "没查", False),
}
METHOD_STATES = {
    "code": ("Written", "已实现", True),
    "partial": ("Placeholder", "空函数", False),
    "missing": ("Missing", "没有", False),
}

# The class that implements a protocol. A protocol that is not listed here has no class in the driver.
CLASSES = {
    "MTLDevice": ["NMV2DeviceMethods", "NativeAdrenoMetalDevice"],
    "MTLBuffer": ["NMV2Buffer"],
    "MTLTexture": ["NMV2Texture"],
    "MTLHeap": ["NMV2Heap"],
    "MTLResidencySet": ["NMV2ResidencySet"],
    "MTLFunction": ["NMV2Function"],
    "MTLFunctionHandle": ["NMV2FunctionHandle"],
    "MTLVisibleFunctionTable": ["NMV2VisibleFunctionTable"],
    "MTLArgumentEncoder": ["NMV2ArgumentEncoder"],
    "MTLLibrary": ["NMV2Library"],
    "MTLDynamicLibrary": ["NMV2DynamicLibrary"],
    "MTLBinaryArchive": ["NMV2BinaryArchive"],
    "MTLComputePipelineState": ["NMV2ComputePipelineState"],
    "MTLRenderPipelineState": ["NMV2RenderPipelineState"],
    "MTLSamplerState": ["NMV2SamplerState"],
    "MTLDepthStencilState": ["NMV2DepthStencilState"],
    "MTLEvent": ["NMV2Event"],
    "MTLSharedEvent": ["NMV2SharedEvent", "NMV2Event"],
    "MTLFence": ["NMV2Fence"],
    "MTLCommandQueue": ["NMV2CommandQueue"],
    "MTLCommandBuffer": ["NMV2CommandBuffer"],
    "MTLBlitCommandEncoder": ["NMV2BlitCommandEncoder"],
    "MTLComputeCommandEncoder": ["NMV2ComputeCommandEncoder"],
    "MTLRenderCommandEncoder": ["NMV2RenderCommandEncoder"],
    "MTLParallelRenderCommandEncoder": ["NMV2ParallelRenderCommandEncoder"],
    "MTLIndirectCommandBuffer": ["NMV2IndirectCommandBuffer"],
    "MTLIndirectRenderCommand": ["NMV2IndirectCommand"],
    "MTLIndirectComputeCommand": ["NMV2IndirectCommand"],
    "MTLCounterSampleBuffer": ["NMV2CounterSampleBuffer"],
    "MTLCounterSet": ["NMV2Counter"],
    "MTLCounter": ["NMV2Counter"],
}
BASES = ["NMV2ResourceGroup", "NMV2Object"]
# Parts of other protocols, objects that only the system makes, and helpers without GPU work of their own.
SKIP = {"MTLCommandEncoder", "MTLAllocation", "MTLResource", "MTLBinding", "MTLBufferBinding", "MTLThreadgroupBinding",
        "MTLTextureBinding", "MTLObjectPayloadBinding", "MTLTensorBinding", "MTLDrawable", "MTLCommandBufferEncoderInfo",
        "MTLLogContainer", "MTLFunctionLog", "MTLFunctionLogDebugLocation", "MTLFunctionStitchingAttribute",
        "MTLFunctionStitchingNode", "MTLCaptureScope", "MTLResourceViewPool"}


def blank_comments(text):
    """Comments and string contents become spaces, so braces in them do not count."""
    pat = re.compile(r'//[^\n]*|/\*.*?\*/|"(?:\\.|[^"\\\n])*"|\'(?:\\.|[^\'\\\n])\'', re.S)

    def sub(m):
        s = m.group(0)
        if s[0] in "\"'":
            return s[0] + " " * (len(s) - 2) + s[-1]
        return re.sub(r"[^\n]", " ", s)

    return pat.sub(sub, text)


def selector_of(signature):
    """'(void)setBuffer:(id)b offset:(NSUInteger)o' -> 'setBuffer:offset:'."""
    out, depth = [], 0
    for ch in signature:
        if ch in "(<[{":
            depth += 1
        elif ch in ")>]}":
            depth -= 1
        elif depth == 0:
            out.append(ch)
            continue
        out.append(" ")
    flat = re.sub(r"__attribute__|API_\w+|NS_\w+", " ", "".join(out))
    keys = re.findall(r"(\w*)\s*:", flat)
    if keys:
        return "".join(k + ":" for k in keys)
    words = re.findall(r"\w+", flat)
    return words[0] if words else ""


def is_placeholder(selector, returns, body):
    """True when the body does nothing with a call that should do something."""
    code = re.sub(r"\(void\)\s*\w+\s*;", " ", body)
    code = re.sub(r"NM_V2_NOTE_UNSUPPORTED\s*\([^;]*\)\s*;", " ", code)
    code = re.sub(r"if\s*\(\s*(?:error|outError|reflection)\s*\)\s*\{?\s*\*\w+\s*=[^;]*;\s*\}?", " ", code)
    code = " ".join(code.split())
    if not code or code == "return;":
        return True
    if not re.fullmatch(r"return\s*(?:\(?\w*\)?\s*)?(?:nil|NULL|nullptr|NO|0u?l*|\{\s*\})\s*;", code, re.I):
        return False
    # A getter that says "no", "none" or "zero" is an answer. A call that should make or do something is not.
    makes = re.match(r"new[A-Z]|makeC|serialize|heap\w+With", selector)
    return ":" in selector and "supports" not in selector and not selector.startswith("minimum") or bool(makes)


def read_methods(text):
    """{class: {selector: 'code' | 'partial'}} of all @implementation blocks, categories included."""
    classes = {}
    for block in re.finditer(r"^@implementation\s+(\w+)[^\n]*\n(.*?)^@end", text, re.S | re.M):
        methods = classes.setdefault(block.group(1), {})
        body = block.group(2)
        pos = 0
        while True:
            m = re.compile(r"^[-]\s*(\([^{;]*)\{", re.M).search(body, pos)
            if not m:
                break
            depth, i = 1, m.end()
            while depth and i < len(body):
                depth += {"{": 1, "}": -1}.get(body[i], 0)
                i += 1
            sig = m.group(1)
            sel = selector_of(sig)
            returns = sig[1:sig.find(")")]
            state = "partial" if is_placeholder(sel, returns, body[m.end():i - 1]) else "code"
            if methods.get(sel) != "code":
                methods[sel] = state
            pos = i
    # A declared property has its getter and setter from the compiler unless the class writes them.
    for block in re.finditer(r"^@interface\s+(\w+)[^\n]*\n(.*?)^@end", text, re.S | re.M):
        methods = classes.setdefault(block.group(1), {})
        for attr, name in re.findall(r"^@property\s*(\([^)]*\))?[^;]*?(\w+)\s*;", block.group(2), re.M):
            methods.setdefault(name, "code")
            if "readonly" not in attr:
                methods.setdefault("set%s%s:" % (name[0].upper(), name[1:]), "code")
    return classes


def count_methods(classes, api):
    protocols = api["protocols"]

    def all_methods(name):
        found = []
        for parent in api["inherits"].get(name, []):
            if parent in protocols:
                found += [s for s in all_methods(parent) if s not in found]
        return found + [s for s in protocols[name] if s not in found]

    groups = []
    for name in protocols:
        if name in SKIP or not protocols[name]:
            continue
        chain = CLASSES.get(name, [])
        items = []
        for sel in all_methods(name):
            state = "missing"
            for cls in chain + (BASES if chain else []):
                if sel in classes.get(cls, {}):
                    state = classes[cls][sel]
                    break
            items.append({"name": sel, "state": state})
        groups.append({"name": name, "items": items})
    unknown = [c for chain in CLASSES.values() for c in chain if c not in classes]
    if unknown:
        raise SystemExit("classes not found in the source: %s" % ", ".join(sorted(set(unknown))))
    return groups


def check_evidence(feature, raw, tests, shaders):
    """Returns what is wrong with a feature's state, or None."""
    kinds = set()
    for item in feature["evidence"]:
        kind, value = item.split(":", 1)
        kinds.add(kind)
        if kind == "code" and not re.search(value, raw):
            return "code not found: " + value
        if kind == "absent" and re.search(value, raw):
            return "now in the source: " + value
        if kind == "test" and not re.search(r"NMV2_RUN_TEST\(%s\b" % re.escape(value), tests):
            return "test not found: " + value
        if kind == "answer":
            method, _, wanted = value.partition("=")
            m = re.search(r"^- \(BOOL\)%s\s*\{\s*return\s+([^;]+);\s*\}" % re.escape(method), raw, re.M)
            if not m or (wanted and m.group(1).strip() != wanted):
                return "the driver does not answer %s" % value
        if kind in ("shader", "refused"):
            if value not in shaders or shaders[value]["ok"] != (kind == "shader"):
                return "shader result differs: " + value
    state = feature["state"]
    if state == "tested" and "test" not in kinds:
        return "'tested' needs a test"
    if state == "code" and not kinds & {"code", "answer", "shader", "test"}:
        return "'code' needs evidence"
    if state == "missing" and not kinds & {"absent", "answer", "refused"}:
        return "'missing' needs evidence"
    return None


def collect():
    sources = sorted(p for p in OBJC.iterdir() if p.suffix in (".mm", ".inc", ".h", ".hpp"))
    objc = "\n".join(p.read_text(encoding="utf-8") for p in sources)
    compiler = "\n".join(p.read_text(encoding="utf-8") for p in sorted((ROOT / "cpp" / "air-to-nir" / "src").iterdir())
                         if p.suffix in (".cpp", ".inc", ".hpp", ".h"))
    pm4 = "\n".join(p.read_text(encoding="utf-8") for p in sorted((ROOT / "cpp" / "pm4-a740" / "src").iterdir())
                    if p.suffix in (".cpp", ".inc", ".hpp", ".h"))
    tests = "\n".join(p.read_text(encoding="utf-8") for p in sorted((OBJC / "tests").iterdir())
                      if p.suffix in (".mm", ".inc"))
    table = json.loads((DATA / "features.json").read_text(encoding="utf-8"))
    shaders = json.loads((DATA / "shader-results.json").read_text(encoding="utf-8"))["results"]
    api = json.loads((DATA / "metal-api.json").read_text(encoding="utf-8"))

    raw = "\n".join((objc, compiler, pm4))
    wrong = ["%s: %s" % (f["name"], w) for f in table["features"] if (w := check_evidence(f, raw, tests, shaders))]
    if wrong:
        raise SystemExit("features.json does not match the source any more:\n  " + "\n  ".join(wrong))

    families = []
    for family in sorted({f["family"] for f in table["features"]}):
        families.append({"name": "Apple%d" % family,
                         "items": [{k: v for k, v in f.items() if k not in ("family", "evidence")}
                                   for f in table["features"] if f["family"] == family]})
    methods = count_methods(read_methods(blank_comments(objc)), api)
    return {"driver": table["driver"], "date": table["date"], "next": table["next"],
            "features": summary(families, FEATURE_STATES),
            "methods": dict(summary(methods, METHOD_STATES), sdk=api["sdk"])}


def summary(groups, states):
    for g in groups:
        g["count"] = {s: sum(i["state"] == s for i in g["items"]) for s in states}
        g["total"] = len(g["items"])
        g["implemented"] = sum(n for s, n in g["count"].items() if states[s][2])
    return {"implemented": sum(g["implemented"] for g in groups), "total": sum(g["total"] for g in groups),
            "count": {s: sum(g["count"][s] for g in groups) for s in states}, "groups": groups}


def both(en, zh):
    return '<span lang="en">%s</span><span lang="zh">%s</span>' % (html.escape(en), html.escape(zh))


def percent(part, whole):
    return "%.1f%%" % (100 * part / whole)


def draw_map(part, states, kind):
    out = ['<ul class="legend">']
    for s, (en, zh, _) in states.items():
        out.append('<li><i class="c %s"></i>%s <b>%d</b></li>' % (s, both(en, zh), part["count"][s]))
    out.append("</ul>")
    groups = part["groups"]
    if kind == "features":
        parts = [("", "", groups)]
    else:
        groups = sorted(groups, key=lambda g: -g["total"])
        parts = [("Metal 1 to 3 (MTL...)", "Metal 1 到 3（MTL…）", [g for g in groups if not g["name"].startswith("MTL4")]),
                 ("Metal 4 (MTL4...)", "Metal 4（MTL4…）", [g for g in groups if g["name"].startswith("MTL4")])]
    for en, zh, members in parts:
        if en:
            done, total = sum(g["implemented"] for g in members), sum(g["total"] for g in members)
            out.append("<h3>%s: %s (%d / %d)</h3>" % (both(en, zh), percent(done, total), done, total))
        out.append('<div class="map %s">%s</div>' % (kind, "".join(draw_group(g, kind) for g in members)))
    return "".join(out)


def draw_group(g, kind):
    cells = []
    for i in g["items"]:
        data = ' data-n="%s"' % html.escape(i["name"])
        if "zh" in i and i["zh"] != i["name"]:
            data += ' data-z="%s"' % html.escape(i["zh"])
        if "note" in i:
            data += ' data-e="%s" data-c="%s"' % (html.escape(i["note"]), html.escape(i["note_zh"]))
        cells.append('<i class="c %s"%s></i>' % (i["state"], data))
    # A protocol with more methods gets a wider box. The name may break before a capital letter.
    width = min(24, max(6, round((g["total"] * 1.9) ** 0.5)))
    name = re.sub(r"^MTL4?", "", g["name"])
    name = re.sub(r"(?<=[a-z])(?=[A-Z])", "<wbr>", name)
    return ('<section style="--w:%d"><h4 title="%s">%s</h4><p>%d / %d</p><div class="cells">%s</div></section>'
            % (width, g["name"], name, g["implemented"], g["total"], "".join(cells)))


def draw_table(part, states, first):
    head = "".join('<th scope="col">%s</th>' % both(en, zh) for en, zh, _ in states.values())
    rows = []
    for g in part["groups"]:
        rows.append('<tr><th scope="row">%s</th>%s<td>%d</td><td>%s</td></tr>' % (
            g["name"], "".join("<td>%d</td>" % g["count"][s] for s in states), g["total"],
            percent(g["implemented"], g["total"])))
    return ('<div class="scroll"><table><thead><tr><th scope="col">%s</th>%s<th scope="col">%s</th><th scope="col">%s</th>'
            '</tr></thead><tbody>%s</tbody></table></div>' % (both(*first), head, both("Total", "总数"),
                                                             both("In the code", "已有代码"), "".join(rows)))


def feature_list(part):
    rows = []
    for g in part["groups"]:
        for i in g["items"]:
            en, zh, _ = FEATURE_STATES[i["state"]]
            note = both(i["note"], i["note_zh"]) if "note" in i else ""
            rows.append('<tr><td>%s</td><th scope="row">%s</th><td class="s"><i class="c %s"></i>%s</td><td>%s</td></tr>' % (
                g["name"], both(i["name"], i["zh"]), i["state"], both(en, zh), note))
    return ('<div class="scroll"><table class="list"><thead><tr><th scope="col">%s</th><th scope="col">%s</th>'
            '<th scope="col">%s</th><th scope="col">%s</th></tr></thead><tbody>%s</tbody></table></div>' % (
                both("Family", "级别"), both("Feature", "功能"), both("State", "状态"), both("Note", "说明"), "".join(rows)))


CHIP_STATES = {
    "works": ("Works", "能用", "tested"),
    "code": ("Code, not tried by us", "有代码，我们没试过", "code"),
    "refused": ("Refused", "拒绝运行", "missing"),
}


def accepted_chips():
    """The driver's own rule: a set of exact chip numbers and the 840 family."""
    text = (ROOT / "schema" / "rust" / "src" / "resource.rs").read_text(encoding="utf-8")
    ids = {n: int(v.replace("_", ""), 16) for n, v in re.findall(r"const (ADRENO\d+_CHIP_\w+): u32 = 0x([0-9a-fA-F_]+);", text)}
    rule = re.search(r"fn is_supported_adreno_chip\(chip_id: u32\) -> bool \{\s*(.*?)\s*\}", text, re.S).group(1)
    family = re.search(r"fn is_adreno840_chip\(chip_id: u32\) -> bool \{\s*\(chip_id & (\w+)\) == (\w+)\s*\}", text)
    exact, families = set(), []
    for term in (t.strip() for t in rule.split("||")):
        m = re.fullmatch(r"chip_id == (ADRENO\d+_CHIP_ID)", term)
        if m:
            exact.add(ids[m.group(1)])
        elif term == "is_adreno840_chip(chip_id)" and family:
            families.append(tuple(ids[x] for x in family.groups()))
        else:
            raise SystemExit("is_supported_adreno_chip has a rule that this script does not know: " + term)
    return lambda chip: chip in exact or any(chip & mask == value for mask, value in families)


def support_page(driver):
    data = json.loads((DATA / "chips.json").read_text(encoding="utf-8"))
    accepted = accepted_chips()
    rows, count = [], {s: 0 for s in CHIP_STATES}
    for c in data["chips"]:
        for chip in filter(None, c["chip_id"].split(", ")):
            if accepted(int(chip, 16)) != (c["state"] != "refused"):
                raise SystemExit("chips.json and the driver disagree about Adreno %s (%s)" % (c["name"], chip))
        en, zh, mark = CHIP_STATES[c["state"]]
        count[c["state"]] += 1
        links = "<br>".join('<a href="%s">%s</a>' % (u, u.split("github.com/")[1]) for u in c["projects"])
        rows.append('<tr><th scope="row">Adreno %s</th><td class="id">%s</td><td>%s</td>'
                    '<td class="s"><i class="c %s"></i>%s</td><td>%s</td><td>%s</td></tr>' % (
                        c["name"], c["chip_id"].replace(", ", "<br>"), c["generation"], mark, both(en, zh),
                        both(c["note"], c["note_zh"]) if "note" in c else "", links))
    head = "".join('<th scope="col">%s</th>' % both(*h) for h in (
        ("GPU", "GPU"), ("Chip number", "芯片编号"), ("Generation", "代"), ("This driver", "本驱动"), ("Note", "说明"),
        ("Other projects", "其他项目")))
    compiled = set(data["shaders"]["compiled"].values())
    if len(compiled) != 1:
        raise SystemExit("support.html says that all models build the same number of shaders")
    values = {
        "DRIVER": driver, "STYLE": style(), "TOTAL": data["shaders"]["total"], "COMPILED": compiled.pop(),
        "LEGEND": '<ul class="legend">%s</ul>' % "".join(
            '<li><i class="c %s"></i>%s <b>%d</b></li>' % (m, both(en, zh), count[s])
            for s, (en, zh, m) in CHIP_STATES.items()),
        "CHIPS": '<div class="scroll"><table class="chips"><thead><tr>%s</tr></thead><tbody>%s</tbody></table></div>' % (
            head, "".join(rows)),
    }
    return fill("support.html", values)


def style():
    return (DATA / "style.css").read_text(encoding="utf-8")


def fill(name, values):
    template = (DATA / name).read_text(encoding="utf-8")
    return re.sub(r"\{\{(\w+)\}\}", lambda k: str(values[k.group(1)]), template)


def page(d):
    f, m = d["features"], d["methods"]
    values = {
        "STYLE": style(), "DRIVER": d["driver"], "DATE": d["date"], "SDK": m["sdk"],
        "F_PCT": percent(f["implemented"], f["total"]), "F_N": f["implemented"], "F_T": f["total"],
        "F_TESTED": f["count"]["tested"],
        "M_PCT": percent(m["implemented"], m["total"]), "M_N": m["implemented"], "M_T": m["total"],
        "F_MAP": draw_map(f, FEATURE_STATES, "features"), "M_MAP": draw_map(m, METHOD_STATES, "methods"),
        "F_TABLE": draw_table(f, FEATURE_STATES, ("Family", "级别")),
        "M_TABLE": draw_table(m, METHOD_STATES, ("Protocol", "接口")), "F_LIST": feature_list(f),
    }
    return fill("page.html", values)


def main():
    args = [a for a in sys.argv[1:] if a != "--check"]
    out = Path(args[0]) if args else ROOT / "docs"
    d = collect()
    files = {"progress.json": json.dumps(d, ensure_ascii=False, indent=1) + "\n", "progress.html": page(d),
             "support.html": support_page(d["driver"])}
    print("features %d/%d (%s), methods %d/%d (%s)" % (
        d["features"]["implemented"], d["features"]["total"], d["features"]["count"],
        d["methods"]["implemented"], d["methods"]["total"], d["methods"]["count"]))
    if "--check" in sys.argv:
        old = [n for n, t in files.items() if not (out / n).exists() or (out / n).read_text(encoding="utf-8") != t]
        if old:
            raise SystemExit("out of date, run tools/progress.py: " + ", ".join(old))
        return
    out.mkdir(parents=True, exist_ok=True)
    for n, t in files.items():
        (out / n).write_text(t, encoding="utf-8")


if __name__ == "__main__":
    main()
