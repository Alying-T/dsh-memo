#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Print report.html to PDF via Edge headless, then add running header/footer with PyMuPDF."""
import os
import re
import shutil
import subprocess
import tempfile
from html import unescape
from urllib.parse import quote

import fitz

HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.dirname(HERE)
ROOT = os.path.dirname(EXP)
HTML = os.path.join(HERE, "report.html")
FINAL = os.path.join(ROOT, "dsh-memo检索算法对比实验报告.pdf")
EDGE = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
FONT = r"C:\Windows\Fonts\STSONG.TTF"

HEADINGS = [
    ("sec1", "研究对象与算法流程"),
    ("s1_1", "1.1　hybrid 路径的打分与条目筛选"),
    ("s1_2", "1.2　文档与实现的版本差异"),
    ("sec2", "相关工作与对比方法"),
    ("sec3", "实验设计与评价指标"),
    ("s3_1", "3.1　合成评测集"),
    ("s3_2", "3.2　评价指标与统计检验"),
    ("sec4", "主结果与显著性检验"),
    ("s4_1", "4.1　总体对比"),
    ("s4_2", "4.2　显著性检验"),
    ("s4_3", "4.3　分题型结果"),
    ("s4_4", "4.4　改写查询分层与命中互补性"),
    ("sec5", "消融实验"),
    ("s5_1", "5.1　融合权重与内容分量构造"),
    ("s5_2", "5.2　半衰期参数"),
    ("s5_3", "5.3　带出半径与交付预算"),
    ("s5_4", "5.4　无相关查询的噪声诊断"),
    ("sec6", "效率与规模扩展性"),
    ("sec7", "讨论与改进建议"),
    ("s7_1", "7.1　机制层面的实验判断"),
    ("s7_2", "7.2　文档与实现的不一致"),
    ("s7_3", "7.3　改进优先级"),
    ("sec8", "实验局限与效度威胁"),
    ("sec9", "复现说明"),
    ("refs", "参考文献"),
]


def norm(s):
    return re.sub(r"\s+", "", s).replace("\u3000", "")


def edge_print(html_path, out_pdf):
    url = "file:///" + quote(html_path.replace("\\", "/"), safe="/:")
    if os.path.exists(out_pdf):
        os.remove(out_pdf)
    profile = tempfile.mkdtemp(prefix="edge_report_")
    cmd = [
        EDGE,
        "--headless=new",
        "--disable-gpu",
        "--no-first-run",
        "--no-default-browser-check",
        "--disable-extensions",
        "--disable-background-networking",
        "--no-pdf-header-footer",
        "--run-all-compositor-stages-before-draw",
        "--virtual-time-budget=15000",
        f"--user-data-dir={profile}",
        f"--print-to-pdf={out_pdf}",
        url,
    ]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=180)
    shutil.rmtree(profile, ignore_errors=True)
    if not os.path.exists(out_pdf):
        raise RuntimeError("Edge did not produce PDF\n" + proc.stderr.decode("utf-8", "ignore")[:2000])
    return proc


def find_heading_pages(doc):
    pages = {}
    targets = [(k, norm(t)) for k, t in HEADINGS]
    for idx in range(3, doc.page_count):
        page = doc[idx]
        d = page.get_text("dict")
        spans = []
        for b in d.get("blocks", []):
            for l in b.get("lines", []):
                for s in l.get("spans", []):
                    if s.get("size", 0) >= 10.7:
                        spans.append(s.get("text", ""))
        joined = norm("".join(spans))
        for key, title in targets:
            if key not in pages and title in joined:
                pages[key] = idx
    return pages


def update_toc(pages):
    with open(HTML, "r", encoding="utf-8") as f:
        html = f.read()
    for key, _ in HEADINGS:
        pg = str(pages.get(key, ""))
        html = re.sub(r'(data-target="%s">)\d+<' % key, r'\g<1>%s<' % pg, html)
        html = re.sub(r'(data-target="%s">)--<' % key, r'\g<1>%s<' % pg, html)
    with open(HTML, "w", encoding="utf-8") as f:
        f.write(html)


def add_toc_links(doc, pages):
    """Make each visible contents row jump to its printed target page."""
    with open(HTML, "r", encoding="utf-8") as f:
        source = f.read()
    page = doc[2]
    right = page.rect.width - 48.2
    pattern = re.compile(
        r'<div class="toc-row[^"]*"><span class="t">(.*?)</span>'
        r'<span class="dots"></span><span class="pg" data-target="([^"]+)">'
    )
    linked = 0
    for match in pattern.finditer(source):
        title = unescape(re.sub(r"<[^>]+>", "", match.group(1)))
        key = match.group(2)
        if key not in pages:
            continue
        rects = page.search_for(title)
        if not rects:
            print("TOC link text not found:", title)
            continue
        rect = rects[0]
        link_rect = fitz.Rect(rect.x0 - 2, rect.y0 - 1.5, right, rect.y1 + 1.5)
        page.insert_link({"kind": fitz.LINK_GOTO, "from": link_rect, "page": pages[key]})
        linked += 1
    print("TOC links:", linked)


def add_page_furniture(in_pdf, out_pdf, pages):
    doc = fitz.open(in_pdf)
    n = doc.page_count
    font = fitz.Font(fontfile=FONT)
    header_fs = 7.8
    gray = (0.33, 0.37, 0.40)
    light = (0.74, 0.76, 0.78)
    top_keys = {"sec1", "sec2", "sec3", "sec4", "sec5", "sec6", "sec7", "sec8", "sec9", "refs"}
    top_pages = sorted((pages[k], k, t) for k, t in HEADINGS if k in top_keys)
    chapter_labels = {f"sec{i}": f"第 {i} 章　{t}" for i, t in enumerate(
        [t for k, t in HEADINGS if k.startswith("sec") and k in top_keys], start=1)}
    chapter_labels["refs"] = "参考文献"
    outline = []
    for key, title in HEADINGS:
        level = 1 if key in top_keys else 2
        label = title
        if key.startswith("sec") and key in top_keys:
            label = key[3:] + "　" + title
        outline.append([level, label, pages[key] + 1])
    doc.set_toc(outline)
    doc.set_metadata({
        "title": "dsh-memo 检索算法对比实验报告",
        "subject": "16 种检索方法的排序质量、主题交付机制与运行效率评测",
        "keywords": "dsh-memo, 检索评测, BM25, 稠密检索, 秩融合",
        "creator": "dsh-memo 检索评测流程",
    })
    for i in range(1, n):
        page = doc[i]
        w, h = page.rect.width, page.rect.height
        left, right = 48.2, w - 48.2
        page.insert_font(fontname="stsong", fontfile=FONT)
        if i == 1:
            rt = "摘　要"
        elif i == 2:
            rt = "目　录"
        else:
            current = [item for item in top_pages if item[0] <= i]
            rt = chapter_labels[current[-1][1]] if current else "技术实验报告"
        page.draw_line(fitz.Point(left, 38.2), fitz.Point(right, 38.2), color=light, width=0.4)
        page.insert_text(fitz.Point(left, 30.5), "dsh-memo 检索算法对比实验报告", fontname="stsong", fontsize=header_fs, color=gray)
        rt_w = font.text_length(rt, header_fs)
        page.insert_text(fitz.Point(right - rt_w, 30.5), rt, fontname="stsong", fontsize=header_fs, color=gray)
        ft = f"— {i} —"
        ft_fs = 8.4
        ft_w = font.text_length(ft, ft_fs)
        page.insert_text(fitz.Point((w - ft_w) / 2, h - 28.5), ft, fontname="stsong", fontsize=ft_fs, color=gray)
    add_toc_links(doc, pages)
    try:
        doc.subset_fonts()
    except Exception as e:
        print("subset_fonts skipped:", e)
    doc.save(out_pdf, garbage=4, deflate=True)
    doc.close()


def main():
    tmpdir = tempfile.mkdtemp(prefix="dsh_report_")
    try:
        draft = os.path.join(tmpdir, "draft.pdf")
        edge_print(HTML, draft)
        doc = fitz.open(draft)
        print("first print pages:", doc.page_count)
        pages = find_heading_pages(doc)
        print("heading pages:", pages)
        doc.close()
        if len(pages) != len(HEADINGS):
            missing = [k for k, _ in HEADINGS if k not in pages]
            raise RuntimeError("missing headings: %s" % missing)
        update_toc(pages)
        draft2 = os.path.join(tmpdir, "draft2.pdf")
        edge_print(HTML, draft2)
        doc = fitz.open(draft2)
        pages2 = find_heading_pages(doc)
        doc.close()
        if pages2 != pages:
            print("page map changed after TOC update, regenerating once:", pages2)
            update_toc(pages2)
            edge_print(HTML, draft2)
            doc = fitz.open(draft2)
            pages3 = find_heading_pages(doc)
            doc.close()
            if pages3 != pages2:
                raise RuntimeError("TOC pagination did not settle: %s vs %s" % (pages2, pages3))
        add_page_furniture(draft2, FINAL, pages2)
        doc = fitz.open(FINAL)
        print("final pages:", doc.page_count, "size:", os.path.getsize(FINAL))
        print("TOC map:", pages2)
        doc.close()
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


if __name__ == "__main__":
    main()