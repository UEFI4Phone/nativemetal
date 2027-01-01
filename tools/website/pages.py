# SPDX-License-Identifier: BSD-2-Clause-Patent
"""The pages of the website. Every text is there in English and Chinese; style.css shows one of them."""
import html
import re
from pathlib import Path

import count
import drawings
import markdown

REPOSITORY = "https://github.com/UEFI4Phone/nativemetal"
MESSAGES = {
    "porting": ("Port in progress", "正在移植"),
    "untested": ("Not tested on a device yet. Reports are welcome.", "暂时未实际测试，欢迎反馈。"),
    "elsewhere": ("We have seen that other projects ported it. Pull requests are welcome here.",
                  "我们已经观察到其他项目已经移植，欢迎在这里提交 PR。"),
    "distant": ("Very different hardware. Pull requests are welcome.", "差距较大，欢迎 PR。"),
}
SHORT = {
    "en": {"porting": "Port in progress", "untested": "Not tested yet", "elsewhere": "Ported elsewhere", "distant": "Very different"},
    "zh": {"porting": "正在移植", "untested": "暂时未实际测试", "elsewhere": "其他项目已移植", "distant": "差距较大"},
}


def both(en, zh, tag="span"):
    return '<%s lang="en">%s</%s><%s lang="zh">%s</%s>' % (tag, en, tag, tag, zh, tag)


def link(address, en, zh=None):
    return '<a href="%s">%s</a>' % (address, both(en, zh) if zh else en)


def file_of(gpu):
    return "adreno-%s.html" % gpu["name"]


def layout(title, body, here=""):
    base = (Path(__file__).parent / "base.html").read_text(encoding="utf-8")
    current = ' aria-current="page"'
    values = {"TITLE_EN": html.escape(title[0]), "TITLE_ZH": html.escape(title[1]), "BODY": body, "REPOSITORY": REPOSITORY,
              "HOME": current if here == "home" else "", "CONTRIBUTE": current if here == "contribute" else "",
              "PROGRESS": current if here == "progress" else ""}
    return re.sub(r"\{\{(\w+)\}\}", lambda key: values[key.group(1)], base)


def credit_list(credits):
    rows = []
    for item in credits:
        name = link(item["url"], html.escape(item["name"])) if item["url"] else html.escape(item["name"])
        people = ", ".join(html.escape(person) for person in item["by"] if person not in item["name"])
        licence = "<small>%s</small>" % html.escape(item["licence"]) if item["licence"] else ""
        rows.append("<li><div>%s%s</div><p>%s%s</p></li>" % (
            name, "<span>%s</span>" % people if people else "", both(html.escape(item["en"]), html.escape(item["zh"])), licence))
    return '<ul class="credits">%s</ul>' % "".join(rows)


def readme_credits(credits, language):
    """The same list as a table for README.md and README.zh.md."""
    head = "| Project | Authors | What it is used for | Licence |" if language == "en" else "| 项目 | 作者 | 用在哪里 | 许可证 |"
    rows = [head, "|---|---|---|---|"]
    for item in credits:
        name = "[%s](%s)" % (item["name"], item["url"]) if item["url"] else item["name"]
        rows.append("| %s | %s | %s | %s |" % (name, ", ".join(item["by"]), item[language], item["licence"]))
    return "\n".join(rows)


def home(gpus, data, credits):
    main_gpu = next(gpu for gpu in gpus if gpu["state"] == "porting")
    features = data["gpus"][main_gpu["name"]]
    cards = []
    for gpu in gpus:
        en, zh = MESSAGES[gpu["state"]]
        cards.append('<li><a href="%s">%s<strong>Adreno %s</strong></a><p>%s</p></li>' % (
            file_of(gpu), drawings.emblem(gpu), gpu["name"], both(html.escape(en), html.escape(zh))))
    steps = "".join("<li><strong>%s</strong><p>%s</p>%s</li>" % (
        both(en[0], zh[0]), both(en[1], zh[1]), "<code>%s</code>" % en[2] if en[2] else "")
        for en, zh in zip(drawings.STEPS["en"], drawings.STEPS["zh"]))
    body = """
<div class="hero">
  <div>
    <h1>%s</h1>
    %s
    <p class="actions">%s %s</p>
  </div>
  <figure>%s<figcaption>%s</figcaption></figure>
</div>
<h2 id="gpus">%s</h2>
<ul class="gpus">%s</ul>
<h2 id="progress">%s <span>%d / %d</span></h2>
%s
%s
<p class="more">%s</p>
<h2>%s</h2>
%s
<ol class="steps">%s</ol>
<h2 id="credit">%s</h2>
%s
%s
""" % (
        both("A Metal driver for Adreno GPUs", "Adreno\u00a0GPU\u00a0的 Metal\u00a0驱动"),
        both("NativeMetal brings native Metal to devices with a Qualcomm Adreno GPU. It compiles shaders straight to the "
             "GPU's own instructions, with fewer layers in between.",
             "NativeMetal 让高通 Adreno GPU 的设备用上原生 Metal。它把着色器直接编译成 Adreno 的 GPU 指令，减少中间层。", "p"),
        link("contribute.html", "Contribute", "参与开发"), link(REPOSITORY, "Source code", "查看源码"),
        drawings.hero(main_gpu),
        both("Adreno draws a picture in tiles. This triangle is cut the way the %s cuts it: every step is %d × %d pixels."
             % (main_gpu["name"], *main_gpu["tile"]),
             "Adreno 把画面切成小块来画。这个三角形是按 %s 的方式切的，每格 %d × %d 像素。" % (main_gpu["name"], *main_gpu["tile"])),
        both("Supported GPUs", "支持的 GPU"),
        "".join(cards),
        both("Metal on the " + main_gpu["name"], main_gpu["name"] + " 上的 Metal"),
        features["implemented"], features["total"], FEATURES_TEXT, feature_grid(features),
        link("progress.html", "Other GPUs and all Metal methods", "其他 GPU 和全部 Metal 方法"),
        both("How it works", "它是怎么工作的"),
        both("A draw call goes through these parts, in this order. The folder is where the code is.",
             "一次绘制按顺序经过这几部分，下面写的是代码所在的文件夹。", "p"), steps,
        both("Credits", "Credit"),
        both("NativeMetal uses code and methods from these projects. Thanks to their authors.",
             "NativeMetal 使用了下面这些项目的代码和方法，感谢它们的作者。", "p"), credit_list(credits))
    return layout(("NativeMetal", "NativeMetal"), body, "home")


def switcher(gpus, here):
    items = "".join('<li><a class="%s" href="%s"%s>%s</a></li>' % (
        gpu["state"], file_of(gpu), ' aria-current="page"' if gpu is here else "", gpu["name"]) for gpu in gpus)
    return '<nav class="switch" aria-label="GPU"><ul>%s</ul></nav>' % items


FEATURES_TEXT = both(
    "Apple2 to Apple7 are Apple's names for the versions of its graphics processors. For details, please see %s." % link(
        "https://developer.apple.com/metal/Metal-Feature-Set-Tables.pdf", "Apple's Metal feature tables"),
    "Apple2 到 Apple7 是苹果对不同版本图形处理器的划分，详情请参考%s。" % link(
        "https://developer.apple.com/metal/Metal-Feature-Set-Tables.pdf", "Metal 功能表"), "p")

ROWS = (
    ("generation", "Command format", "命令格式", lambda g: both("generation %d" % g["generation"], "第 %d 代" % g["generation"])),
    ("tile", "Tile step", "图块步长", lambda g: "%d × %d" % tuple(g["tile"])),
    ("ccu", "Render units (CCU)", "渲染单元（CCU）", lambda g: g["ccu"]),
    ("slices", "Slices", "分片（slice）", lambda g: g.get("slices", "")),
    ("registers", "Shader registers (vec4)", "着色器寄存器（vec4）", lambda g: g["registers"]),
)


def values_table(gpu, reference):
    """The values of a GPU, next to those of the one that runs on a device."""
    compare = gpu is not reference
    head = "<th></th><th scope=\"col\">Adreno %s</th>" % gpu["name"]
    if compare:
        head += '<th scope="col">Adreno %s</th>' % reference["name"]
    rows = []
    for key, en, zh, show in ROWS:
        if key not in gpu and key not in reference:
            continue
        cells = "<td>%s</td>" % show(gpu)
        if compare:
            differs = gpu.get(key) != reference.get(key)
            cells = '<td%s>%s</td><td>%s</td>' % (' class="differs"' if differs else "", show(gpu), show(reference))
        rows.append('<tr><th scope="row">%s</th>%s</tr>' % (both(en, zh), cells))
    return '<table class="values"><thead><tr>%s</tr></thead><tbody>%s</tbody></table>' % (head, "".join(rows))


def legend(states, counts):
    return '<ul class="legend">%s</ul>' % "".join(
        '<li><i class="mark %s"></i>%s <b>%d</b></li>' % (state, both(en, zh), counts[state])
        for state, (en, zh, _) in states.items())


def grid(groups, states):
    """One square for each feature or method. site.js shows the text of a square under the pointer."""
    out = []
    for group in groups:
        squares = []
        for item in group["items"]:
            en, zh, _ = states[item["state"]]
            if item["state"] == "tested":
                en, zh = en + " (on a computer)", zh + "（在电脑上）"
            if "note" in item:
                en, zh = en + ": " + item["note"], zh + "：" + item["note_zh"]
            names = (item["name"], item.get("zh", item["name"]))
            squares.append('<i class="mark %s" data-en="%s" data-zh="%s"></i>' % (
                item["state"], *(html.escape(name + "\n" + text) for name, text in zip(names, (en, zh)))))
        # A long name may break before a capital letter. A group with more squares gets a wider box.
        name = re.sub(r"(?<=[a-z])(?=[A-Z])", "<wbr>", re.sub(r"^MTL4?", "", group["name"]))
        width = min(24, max(6, round((group["total"] * 1.9) ** .5)))
        out.append('<section style="--squares:%d"><h4>%s</h4><p>%d / %d</p><div>%s</div></section>' % (
            width, name, group["implemented"], group["total"], "".join(squares)))
    return '<div class="grid">%s</div>' % "".join(out)


def feature_grid(features):
    return legend(count.FEATURE_STATES, features["count"]) + '<div class="large">%s</div>' % grid(
        features["groups"], count.FEATURE_STATES)


def feature_lists(features):
    out = ['<label class="filter"><input type="checkbox" id="gaps">%s</label>' % both(
        "Show only what is not done", "只看还没完成的")]
    for family in features["groups"]:
        items = []
        for item in family["items"]:
            done = count.FEATURE_STATES[item["state"]][2]
            note = "<small>%s</small>" % both(html.escape(item["note"]), html.escape(item["note_zh"])) if "note" in item else ""
            items.append('<li%s><i class="mark %s"></i><div>%s%s</div></li>' % (
                ' class="done"' if done else "", item["state"],
                both(html.escape(item["name"]), html.escape(item["zh"])), note))
        out.append('<section><h3>%s <span>%d / %d</span></h3><ul class="features">%s</ul></section>' % (
            family["name"], family["implemented"], family["total"], "".join(items)))
    return "<details><summary>%s</summary>%s</details>" % (both("All features as a list", "全部功能列表"), "".join(out))


def gpu_page(gpu, gpus, data):
    reference = next(g for g in gpus if g["state"] == "porting")
    en, zh = MESSAGES[gpu["state"]]
    body = [switcher(gpus, gpu), '<div class="gpu %s">%s<div><h1>Adreno %s</h1>%s' % (
        gpu["state"], drawings.emblem(gpu), gpu["name"], both(en, zh, "p"))]
    for device in gpu["devices"]:
        body.append(both("Runs on the %s, with driver %s." % (device["en"], device["driver"]),
                         "真机：%s，驱动版本 %s。" % (device["zh"], device["driver"]), "p"))
    if gpu["state"] == "untested":
        body.append(both("This GPU uses the same code as the Adreno %s. If you have a device with it, please %s." % (
                             reference["name"], link(REPOSITORY + "/issues/new/choose", "tell us how it goes")),
                         "这个 GPU 和 Adreno %s 使用同一套代码。如果你有这个 GPU 的设备，欢迎%s。" % (
                             reference["name"], link(REPOSITORY + "/issues/new/choose", "告诉我们测试结果")), "p"))
    body.append("</div></div>")

    if gpu["state"] in ("elsewhere", "distant"):
        body.append("<h2>%s</h2>" % both("Projects that run on it", "已经移植的项目"))
        body.append(both("Separate projects with their own state and licence. When you bring code over, keep its authors.",
                         "它们是独立的项目，进度和许可证以各自的说明为准。把代码带过来时，请保留原作者。", "p"))
        body.append("<ul>%s</ul>" % "".join("<li>%s</li>" % link("https://github.com/" + p, p) for p in gpu["projects"]))
        body.append("<h2>%s</h2>" % both("What is different", "有哪些不同"))
        if gpu["generation"] < 7:
            body.append(both("This repository writes commands for generations 7 and 8. Generation %d needs its own code for "
                             "that part." % gpu["generation"],
                             "本仓库生成的是第 7 代和第 8 代的命令。第 %d 代的这一部分要单独写。" % gpu["generation"], "p"))
        body.append(values_table(gpu, reference))
        body.append(both("The values come from Mesa. %s lists the steps." % link("contribute.html#adding-a-gpu", "Adding a GPU"),
                         "数值来自 Mesa。具体步骤见%s。" % link("contribute.html#移植新的-gpu", "移植新的 GPU"), "p"))
    else:
        features = data["gpus"][gpu["name"]]
        body.append("<h2>%s <span>%d / %d</span></h2>" % (
            "Metal", features["implemented"], features["total"]))
        body.append(FEATURES_TEXT)
        body.append(feature_grid(features))
        body.append(feature_lists(features))
        body.append("<h2>%s</h2>" % both("Values", "参数"))
        body.append(values_table(gpu, reference))
    return layout(("Adreno " + gpu["name"], "Adreno " + gpu["name"]), "".join(body))


def progress_page(gpus, data):
    body = ["<h1>%s</h1>" % both("Progress", "进度"),
            both("The support matrix of some GPUs, and how far the support has come.",
                 "这里展示部分 GPU 的支持矩阵和支持进度。", "p")]
    shown = []
    for gpu in gpus:
        features = data["gpus"].get(gpu["name"])
        if not features:
            continue
        same = next((name for name, other in shown if other == features), None)
        body.append('<h2><a href="%s">Adreno %s</a> <span>%d / %d</span></h2>' % (
            file_of(gpu), gpu["name"], features["implemented"], features["total"]))
        body.append(both(*MESSAGES[gpu["state"]], "p"))
        if same:
            body.append(both("The same features as the Adreno %s." % same, "功能和 Adreno %s 相同。" % same, "p"))
            continue
        shown.append((gpu["name"], features))
        body.append(feature_grid(features))
    methods = data["methods"]
    body.append("<h2>%s <span>%d / %d</span></h2>" % (
        both("Metal methods", "Metal 方法"), methods["implemented"], methods["total"]))
    body.append(both("Every method of the public Metal protocols in the %s SDK, the same for all GPUs. A placeholder accepts "
                     "the call and does nothing. The system's own base class answers some of the missing device methods."
                     % methods["sdk"],
                     "%s SDK 里 Metal 公开接口的全部方法，所有 GPU 都一样。“空函数”会接受调用，但什么都不做。缺少的设备方法里，"
                     "有一部分由系统自带的基类回答。" % methods["sdk"], "p"))
    body.append(legend(count.METHOD_STATES, methods["count"]))
    groups = sorted(methods["groups"], key=lambda group: -group["total"])
    for title, members in (("Metal 1–3", [g for g in groups if not g["name"].startswith("MTL4")]),
                           (both("Metal 4, off by default", "Metal 4，默认关闭"), [g for g in groups if g["name"].startswith("MTL4")])):
        done, total = (sum(g[key] for g in members) for key in ("implemented", "total"))
        body.append("<h3>%s <span>%d / %d</span></h3>%s" % (title, done, total, grid(members, count.METHOD_STATES)))
    return layout(("Progress", "进度"), "".join(body), "progress")


def contribute_page(english, chinese):
    parts = []
    for language, text in (("en", english), ("zh", chinese)):
        # The website has its own language button.
        text = re.sub(r"^\[[^\]]+\]\(CONTRIBUTING[^)]*\)\n", "", text, flags=re.M)
        parts.append('<article class="text" lang="%s">%s</article>' % (language, markdown.convert(text)))
    return layout(("Contributing", "参与开发"), "".join(parts), "contribute")
