# SPDX-License-Identifier: BSD-2-Clause-Patent
"""Counts what the driver implements. build.py puts the result on the website and into docs/progress.json.

Two counts, neither typed by hand:

* Metal features (Apple2 to Apple7 of Apple's feature table). features.json gives each feature a state and the evidence
  for it. The evidence is looked up in the source every time; a state whose evidence is gone stops the script, so the
  website cannot keep a claim that the code no longer backs. A GPU that differs has its own state under "on".
* Metal methods. metal-api.json lists the instance methods of Metal's public protocols; the script finds each one in the
  Objective-C source and tells a written method from a placeholder.
"""
import json
import re
from pathlib import Path

DATA = Path(__file__).resolve().parent
ROOT = DATA.parent.parent
OBJC = ROOT / "objc" / "NativeAdrenoMetalV2"

# state: (English, Chinese, counts as implemented)
FEATURE_STATES = {
    "tested": ("Tested", "已经测试", True),
    "code": ("Code, not verified", "有代码，未验证", True),
    "partial": ("Partly works", "部分可用", False),
    "unported": ("Not ported yet", "暂未移植", False),
    "no-hardware": ("Not in the GPU", "没有相应功能", False),
    "unknown": ("Not determined yet", "暂未确定", False),
}
METHOD_STATES = {
    "code": ("Written", "已实现", True),
    "partial": ("Placeholder", "空函数", False),
    "unported": ("Not ported yet", "暂未移植", False),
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
    "MTLTensor": ["NMV2Tensor"],
    "MTL4CommandQueue": ["NM4CommandQueue", "NM4Object"],
    "MTL4CommandBuffer": ["NM4CommandBuffer", "NM4Object"],
    "MTL4CommandAllocator": ["NM4CommandAllocator", "NM4Object"],
    "MTL4ArgumentTable": ["NM4ArgumentTable", "NM4Object"],
    "MTL4RenderCommandEncoder": ["NM4Encoder"],
    "MTL4ComputeCommandEncoder": ["NM4Encoder"],
    "MTL4MachineLearningCommandEncoder": ["NM4MLEncoder"],
    "MTL4MachineLearningPipelineState": ["NMV2MTL4MachineLearningPipelineState"],
    "MTL4CommitFeedback": ["NM4CommitFeedback"],
    "MTL4Compiler": ["NM4Compiler", "NM4Object"],
    "MTL4CompilerTask": ["NM4CompilerTask"],
    "MTL4PipelineDataSetSerializer": ["NM4Serializer"],
    "MTL4Archive": ["NM4Archive"],
}
BASES = ["NMV2ResourceGroup", "NMV2Object"]
# Parts of other protocols, objects that only the system makes, and helpers without GPU work of their own.
SKIP = {"MTLCommandEncoder", "MTL4CommandEncoder", "MTLAllocation", "MTLResource", "MTLBinding", "MTLBufferBinding",
        "MTLThreadgroupBinding",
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
            state = "unported"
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
            m = re.search(r"^- \(BOOL\)%s\s*\{\s*return\s+(?:nm_app_report::answer\(_cmd,\s*(\w+)\)|([^;]+));\s*\}" % re.escape(method),
                          raw, re.M)
            if not m or (wanted and (m.group(1) or m.group(2)).strip() != wanted):
                return "the driver does not answer %s" % value
        if kind in ("shader", "refused"):
            if value not in shaders or shaders[value]["ok"] != (kind == "shader"):
                return "shader result differs: " + value
    state = feature["state"]
    if state == "tested" and "test" not in kinds:
        return "'tested' needs a test"
    if state == "code" and not kinds & {"code", "answer", "shader", "test"}:
        return "'code' needs evidence"
    if state in ("unported", "no-hardware") and not kinds & {"absent", "answer", "refused"}:
        return "'%s' needs evidence" % state
    if state == "no-hardware" and "note" not in feature:
        return "'no-hardware' needs a note that says how that was found out"
    return None


def with_parts(text):
    """Puts the files that hold only methods at the place where a class includes them."""
    def part(m):
        path = OBJC / m.group(1)
        found = path.read_text(encoding="utf-8") if path.is_file() else "@implementation"
        return m.group(0) if "@implementation" in found else found

    return re.sub(r'^#include "(\w+\.inc)"$', part, text, flags=re.M)


def read_folder(folder, suffixes):
    return "\n".join(p.read_text(encoding="utf-8") for p in sorted(folder.iterdir()) if p.suffix in suffixes)


def collect(gpus):
    """{"driver", "date", "methods", "gpus": {name: features}}; only GPUs that the driver accepts have features."""
    objc = read_folder(OBJC, (".mm", ".inc", ".h", ".hpp"))
    compiler = read_folder(ROOT / "cpp" / "air-to-nir" / "src", (".cpp", ".inc", ".hpp", ".h"))
    pm4 = read_folder(ROOT / "cpp" / "pm4-a740" / "src", (".cpp", ".inc", ".hpp", ".h"))
    tests = read_folder(OBJC / "tests", (".mm", ".inc"))
    table = json.loads((DATA / "features.json").read_text(encoding="utf-8"))
    shaders = json.loads((DATA / "shader-results.json").read_text(encoding="utf-8"))["results"]
    api = json.loads((DATA / "metal-api.json").read_text(encoding="utf-8"))

    raw = "\n".join((objc, compiler, pm4))
    wrong = []
    for feature in table["features"]:
        for claim in (feature, *feature.get("on", {}).values()):
            problem = check_evidence(claim, raw, tests, shaders)
            if problem:
                wrong.append("%s: %s" % (feature["name"], problem))
    if wrong:
        raise SystemExit("features.json does not match the source any more:\n  " + "\n  ".join(wrong))

    accepts = accepted_chips()
    for gpu in gpus:
        if "chip" in gpu and accepts(int(gpu["chip"], 16)) != ("driver" in gpu):
            raise SystemExit("schema/gpus.json and is_supported_adreno_chip disagree about Adreno " + gpu["name"])
    methods = count_methods(read_methods(blank_comments(with_parts(objc))), api)
    return {"driver": table["driver"], "date": table["date"],
            "gpus": {gpu["name"]: features_on(gpu["name"], table["features"]) for gpu in gpus if "driver" in gpu},
            "methods": dict(summary(methods, METHOD_STATES), sdk=api["sdk"])}


def features_on(gpu, features):
    families = {}
    for feature in features:
        item = {key: value for key, value in feature.items() if key not in ("family", "evidence", "on")}
        own = feature.get("on", {}).get(gpu)
        if own:
            item.update({key: value for key, value in own.items() if key != "evidence"})
        families.setdefault("Apple%d" % feature["family"], []).append(item)
    return summary([{"name": name, "items": items} for name, items in families.items()], FEATURE_STATES)


def accepted_chips():
    """The driver's own rule: a set of exact chip numbers and the 840 family."""
    text = (ROOT / "schema" / "rust" / "src" / "resource.rs").read_text(encoding="utf-8")
    ids = {name: int(value.replace("_", ""), 16)
           for name, value in re.findall(r"const (ADRENO\d+_CHIP_\w+): u32 = 0x([0-9a-fA-F_]+);", text)}
    rule = re.search(r"fn is_supported_adreno_chip\(chip_id: u32\) -> bool \{\s*(.*?)\s*\}", text, re.S).group(1)
    family = re.search(r"fn is_adreno840_chip\(chip_id: u32\) -> bool \{\s*\(chip_id & (\w+)\) == (\w+)\s*\}", text)
    exact, families = set(), []
    for term in (part.strip() for part in rule.split("||")):
        match = re.fullmatch(r"chip_id == (ADRENO\d+_CHIP_ID)", term)
        if match:
            exact.add(ids[match.group(1)])
        elif term == "is_adreno840_chip(chip_id)" and family:
            families.append(tuple(ids[name] for name in family.groups()))
        else:
            raise SystemExit("is_supported_adreno_chip has a rule that this script does not know: " + term)
    return lambda chip: chip in exact or any(chip & mask == value for mask, value in families)


def summary(groups, states):
    for group in groups:
        group["count"] = {state: sum(i["state"] == state for i in group["items"]) for state in states}
        group["total"] = len(group["items"])
        group["implemented"] = sum(n for state, n in group["count"].items() if states[state][2])
    return {"implemented": sum(g["implemented"] for g in groups), "total": sum(g["total"] for g in groups),
            "count": {state: sum(g["count"][state] for g in groups) for state in states}, "groups": groups}
