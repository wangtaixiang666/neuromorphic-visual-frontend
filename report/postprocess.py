# 对 pandoc 生成的 docx 做版式处理：字体、行距、缩进、表格、页眉页脚
import re
import docx
import docx.text.paragraph
from docx.shared import Pt, Cm, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_LINE_SPACING
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml.ns import qn
from docx.oxml import OxmlElement
import sys

SRC = sys.argv[1] if len(sys.argv) > 1 else "raw.docx"
DST = sys.argv[2] if len(sys.argv) > 2 else "类脑计算期末报告.docx"

SONG, HEI, TNR, MONO = "宋体", "黑体", "Times New Roman", "Consolas"


def set_run_font(run, cn=SONG, size=12, bold=None, ascii_font=TNR, color=None):
    run.font.name = ascii_font
    run.font.size = Pt(size)
    if bold is not None:
        run.font.bold = bold
    if color:
        run.font.color.rgb = color
    rpr = run._element.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.append(rfonts)
    rfonts.set(qn("w:eastAsia"), cn)
    rfonts.set(qn("w:ascii"), ascii_font)
    rfonts.set(qn("w:hAnsi"), ascii_font)


def fmt_para(p, cn=SONG, size=12, bold=False, align=None, before=0, after=2,
             line=1.5, indent_chars=0, keep_next=False, color=None):
    pf = p.paragraph_format
    pf.space_before = Pt(before)
    pf.space_after = Pt(after)
    pf.line_spacing = line
    pf.first_line_indent = Pt(size * indent_chars)
    if align is not None:
        p.alignment = align
    pf.keep_with_next = keep_next
    pf.widow_control = True
    for r in p.runs:
        set_run_font(r, cn, size, bold, color=color)


def shade(cell, hexcolor):
    tcPr = cell._element.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), hexcolor)
    tcPr.append(shd)


def table_borders(table):
    tbl = table._element
    tblPr = tbl.tblPr
    borders = OxmlElement("w:tblBorders")
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        el = OxmlElement(f"w:{edge}")
        el.set(qn("w:val"), "single")
        el.set(qn("w:sz"), "6")
        el.set(qn("w:space"), "0")
        el.set(qn("w:color"), "808080")
        borders.append(el)
    tblPr.append(borders)


def fit_columns(table, ncols, total_cm=14.6):
    # 按内容长度分配列宽，并禁止行跨页
    weights, need = [], []
    for ci in range(ncols):
        lens, tokens = [], [4]
        for row in table.rows:
            if ci < len(row.cells):
                t = row.cells[ci].text
                lens.append(sum(2 if ord(ch) > 127 else 1 for ch in t))
                for w in t.split():
                    tokens.append(len(w))
        weights.append(max(lens + [6]))
        need.append(max(tokens) * 0.175 + 0.35)
    s = sum(weights)
    widths = [min(6.6, max(2.4, need[i], total_cm * weights[i] / s)) for i in range(ncols)]
    if sum(widths) > total_cm:
        widths = [w * total_cm / sum(widths) for w in widths]

    table.autofit = False
    tblPr = table._element.tblPr
    layout = OxmlElement("w:tblLayout")
    layout.set(qn("w:type"), "fixed")
    tblPr.append(layout)

    for ci, w in enumerate(widths):
        table.columns[ci].width = Cm(w)
        for row in table.rows:
            if ci < len(row.cells):
                row.cells[ci].width = Cm(w)

    for ri, row in enumerate(table.rows):
        trPr = row._tr.get_or_add_trPr()
        cant = OxmlElement("w:cantSplit")
        trPr.append(cant)
        if ri == 0:
            trPr.append(OxmlElement("w:tblHeader"))
        if ri < len(table.rows) - 1:
            for cell in row.cells:
                for p in cell.paragraphs:
                    p.paragraph_format.keep_with_next = True


def add_field(paragraph, instr):
    fld = OxmlElement("w:fldSimple")
    fld.set(qn("w:instr"), instr)
    r = OxmlElement("w:r")
    rPr = OxmlElement("w:rPr")
    rFonts = OxmlElement("w:rFonts")
    rFonts.set(qn("w:ascii"), TNR)
    rFonts.set(qn("w:hAnsi"), TNR)
    rFonts.set(qn("w:eastAsia"), SONG)
    sz = OxmlElement("w:sz")
    sz.set(qn("w:val"), "19")
    rPr.append(rFonts)
    rPr.append(sz)
    r.append(rPr)
    t = OxmlElement("w:t")
    t.text = "1"
    r.append(t)
    fld.append(r)
    paragraph._p.append(fld)


def style_footnotes(doc, cn=SONG, size=9):
    # 脚注不在 doc.paragraphs 中，需直接改 footnotes.xml
    for rel in doc.part.rels.values():
        if "footnotes" not in rel.reltype:
            continue
        part = rel.target_part
        root = part.element if hasattr(part, "element") else None
        if root is None:
            from lxml import etree
            root = etree.fromstring(part.blob)
        for r in root.iter(qn("w:r")):
            rPr = r.find(qn("w:rPr"))
            if rPr is None:
                rPr = OxmlElement("w:rPr")
                r.insert(0, rPr)
            for tag in ("w:rFonts", "w:sz", "w:szCs", "w:color"):
                for el in rPr.findall(qn(tag)):
                    rPr.remove(el)
            rfonts = OxmlElement("w:rFonts")
            rfonts.set(qn("w:ascii"), TNR)
            rfonts.set(qn("w:hAnsi"), TNR)
            rfonts.set(qn("w:eastAsia"), cn)
            rPr.append(rfonts)
            for tag in ("w:sz", "w:szCs"):
                sz = OxmlElement(tag)
                sz.set(qn("w:val"), str(int(size * 2)))
                rPr.append(sz)
        if hasattr(part, "element"):
            part.element = root
        else:
            part._blob = None
            part._element = root


doc = docx.Document(SRC)

# 删掉 pandoc 由图片 alt 生成的重复编号行，图注由正文的 custom-style 提供
for _p in list(doc.paragraphs):
    if _p.style.name == "Image Caption" and re.match(r"^图\s*\d+$", _p.text.strip()):
        _p._element.getparent().remove(_p._element)

# 页面设置
for sec in doc.sections:
    sec.page_width, sec.page_height = Cm(21.0), Cm(29.7)
    sec.top_margin, sec.bottom_margin = Cm(2.6), Cm(2.5)
    sec.left_margin, sec.right_margin = Cm(3.0), Cm(3.0)
    sec.header_distance, sec.footer_distance = Cm(1.5), Cm(1.5)

STYLE = {
    "Title": dict(cn=HEI, size=21, bold=True, align=WD_ALIGN_PARAGRAPH.CENTER,
                  before=6, after=6, line=1.3, indent_chars=0),
    "副标题": dict(cn=SONG, size=12, bold=False, align=WD_ALIGN_PARAGRAPH.CENTER,
                 before=0, after=4, line=1.3, color=RGBColor(0x44, 0x44, 0x44)),
    "作者信息": dict(cn=SONG, size=10.5, bold=False, align=WD_ALIGN_PARAGRAPH.CENTER,
                  before=2, after=18, line=1.3),
    "摘要标题": dict(cn=HEI, size=11, bold=True, align=WD_ALIGN_PARAGRAPH.LEFT,
                  before=6, after=4, line=1.3),
    "摘要": dict(cn=SONG, size=10.5, bold=False, align=WD_ALIGN_PARAGRAPH.JUSTIFY,
               before=0, after=2, line=1.35, indent_chars=2),
    "关键词": dict(cn=SONG, size=10.5, bold=False, align=WD_ALIGN_PARAGRAPH.JUSTIFY,
                before=2, after=12, line=1.35, indent_chars=2),
    "Heading 1": dict(cn=HEI, size=15, bold=True, align=WD_ALIGN_PARAGRAPH.LEFT,
                      before=12, after=6, line=1.25, keep_next=True,
                      color=RGBColor(0, 0, 0)),
    "Heading 2": dict(cn=HEI, size=13, bold=True, align=WD_ALIGN_PARAGRAPH.LEFT,
                      before=9, after=5, line=1.25, keep_next=True,
                      color=RGBColor(0, 0, 0)),
    "Heading 3": dict(cn=HEI, size=12, bold=True, align=WD_ALIGN_PARAGRAPH.LEFT,
                      before=10, after=5, line=1.25, keep_next=True,
                      color=RGBColor(0, 0, 0)),
    "Body Text": dict(cn=SONG, size=12, align=WD_ALIGN_PARAGRAPH.JUSTIFY, after=1,
                      line=1.40, indent_chars=2),
    "First Paragraph": dict(cn=SONG, size=12, align=WD_ALIGN_PARAGRAPH.JUSTIFY, after=1,
                            line=1.40, indent_chars=2),
    "Normal": dict(cn=SONG, size=12, align=WD_ALIGN_PARAGRAPH.JUSTIFY, after=1,
                   line=1.40, indent_chars=2),
    "图注": dict(cn=SONG, size=10.5, align=WD_ALIGN_PARAGRAPH.CENTER, before=3, after=8,
              line=1.2, indent_chars=0),
    "表注": dict(cn=SONG, size=10.5, align=WD_ALIGN_PARAGRAPH.CENTER, before=6, after=3,
              line=1.2, indent_chars=0, keep_next=True),
    "List Paragraph": dict(cn=SONG, size=12, align=WD_ALIGN_PARAGRAPH.JUSTIFY, after=2,
                           line=1.5, indent_chars=0),
}

for p in doc.paragraphs:
    name = p.style.name
    cfg = STYLE.get(name)
    if cfg:
        fmt_para(p, **cfg)
    elif name.startswith("Source"):
        fmt_para(p, cn=MONO, size=8, align=WD_ALIGN_PARAGRAPH.LEFT, after=0,
                 line=1.0, indent_chars=0)
        p.paragraph_format.line_spacing = Pt(9.6)
        for r in p.runs:
            set_run_font(r, MONO, 8, ascii_font=MONO)

# 参考文献条目：小一号字、行距略紧，与正文区分
in_ref = False
for p in doc.paragraphs:
    name = p.style.name
    if name == "Heading 1":
        in_ref = p.text.strip().startswith("参考文献")
        continue
    if in_ref and p.text.strip():
        fmt_para(p, cn=SONG, size=10, align=WD_ALIGN_PARAGRAPH.JUSTIFY, after=0,
                 line=1.2, indent_chars=0)

# 表格
for ti, t in enumerate(doc.tables):
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    table_borders(t)
    ncols = len(t.columns)
    fit_columns(t, ncols)
    for ri, row in enumerate(t.rows):
        for ci, cell in enumerate(row.cells):
            cell.vertical_alignment = 1  # center
            for p in cell.paragraphs:
                p.paragraph_format.space_before = Pt(2)
                p.paragraph_format.space_after = Pt(2)
                p.paragraph_format.line_spacing = 1.15
                p.paragraph_format.first_line_indent = Pt(0)
                p.alignment = (WD_ALIGN_PARAGRAPH.CENTER if (ri == 0 or ci > 0)
                               else WD_ALIGN_PARAGRAPH.LEFT)
                for r in p.runs:
                    set_run_font(r, HEI if ri == 0 else SONG, 10, bold=(ri == 0))
            if ri == 0:
                shade(cell, "EFEFEF")

# 表格后留一点空隙，避免正文紧贴表格下边框
_body = doc.element.body
for _el in list(_body.iterchildren()):
    if _el.tag == qn("w:tbl"):
        _nx = _el.getnext()
        if _nx is not None and _nx.tag == qn("w:p"):
            docx.text.paragraph.Paragraph(_nx, doc).paragraph_format.space_before = Pt(7)

# 图片：限制宽度不超版心；图片与图注保持同页
max_w = Cm(14.9)
for p in doc.paragraphs:
    has_img = bool(p._element.findall(".//" + qn("w:drawing")))
    if has_img:
        p.paragraph_format.keep_with_next = True
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.first_line_indent = Pt(0)
        p.paragraph_format.space_before = Pt(6)
        p.paragraph_format.space_after = Pt(2)
for shp in doc.inline_shapes:
    if shp.width > max_w:
        ratio = max_w / shp.width
        shp.width = int(shp.width * ratio)
        shp.height = int(shp.height * ratio)

# 页眉页脚：先统一 Footer 样式字体
try:
    fs = doc.styles["Footer"]
    fs.font.name = TNR
    fs.font.size = Pt(9.5)
    fs.element.rPr.rFonts.set(qn("w:eastAsia"), SONG)
except Exception as e:
    print("footer style skip:", e)

for sec in doc.sections:
    hp = sec.header.paragraphs[0]
    hp.text = ""
    hp.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    r = hp.add_run("类脑计算期末报告")
    set_run_font(r, SONG, 9, color=RGBColor(0x66, 0x66, 0x66))
    pPr = hp._p.get_or_add_pPr()
    pbdr = OxmlElement("w:pBdr")
    bottom = OxmlElement("w:bottom")
    bottom.set(qn("w:val"), "single")
    bottom.set(qn("w:sz"), "4")
    bottom.set(qn("w:space"), "1")
    bottom.set(qn("w:color"), "BFBFBF")
    pbdr.append(bottom)
    pPr.append(pbdr)

    fp = sec.footer.paragraphs[0]
    fp.text = ""
    fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    pPr = fp._p.get_or_add_pPr()
    rPr = OxmlElement("w:rPr")
    rf = OxmlElement("w:rFonts")
    rf.set(qn("w:ascii"), TNR); rf.set(qn("w:hAnsi"), TNR); rf.set(qn("w:eastAsia"), SONG)
    rPr.append(rf)
    for tag in ("w:sz", "w:szCs"):
        el = OxmlElement(tag); el.set(qn("w:val"), "19"); rPr.append(el)
    pPr.append(rPr)
    r1 = fp.add_run("— ")
    set_run_font(r1, SONG, 9.5)
    add_field(fp, "PAGE")
    r2 = fp.add_run(" —")
    set_run_font(r2, SONG, 9.5)


# 标题：在冒号处断行，避免把词拆开
for para in doc.paragraphs:
    if para.style.name == "Title" and "：" in para.text:
        text = para.text
        head, tail = text.split("：", 1)
        for r in list(para.runs):
            r._element.getparent().remove(r._element)
        r1 = para.add_run(head + "：")
        set_run_font(r1, HEI, 19, bold=True)
        r1.add_break()
        r2 = para.add_run(tail)
        set_run_font(r2, HEI, 19, bold=True)
        break

doc.save(DST)
print("saved", DST)
