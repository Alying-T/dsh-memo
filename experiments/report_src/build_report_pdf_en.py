#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Print report_en.html to PDF via Edge headless, then add running header/footer with PyMuPDF."""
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
HTML = os.path.join(HERE, "report_en.html")
FINAL = os.path.join(ROOT, "dsh-memo Retrieval Benchmark Report.pdf")
EDGE = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
FONT = r"C:\Windows\Fonts\times.ttf"

HEADINGS = [
    ("sec1", "Overview of the System and Algorithm Process"),
    ("s1_1", "1.1 Scoring and Item Selection in the Hybrid Path"),
    ("s1_2", "1.2 Version Differences between Documentation and Implementation"),
    ("sec2", "Related Work and Compared Methods"),
    ("sec3", "Experimental Design and Evaluation Metrics"),
    ("s3_1", "3.1 Synthetic Evaluation Set"),
    ("s3_2", "3.2 Evaluation Metrics and Statistical Tests"),
    ("sec4", "Main Results and Significance Tests"),
    ("s4_1", "4.1 Overall Comparison"),
    ("s4_2", "4.2 Significance Tests"),
    ("s4_3", "4.3 Results by Query Category"),
    ("s4_4", "4.4 Paraphrase Strata and Hit Complementarity"),
    ("sec5", "Ablation Studies"),
    ("s5_1", "5.1 Fusion Weight and Content Component Construction"),
    ("s5_2", "5.2 Half-Life Parameter"),
    ("s5_3", "5.3 Carry Radius and Delivery Budget"),
    ("s5_4", "5.4 Noise Diagnosis on Queries without Relevant Memories"),
    ("sec6", "Efficiency and Scalability"),
    ("sec7", "Discussion and Improvement Recommendations"),
    ("s7_1", "7.1 Mechanistic Findings from the Experiments"),
    ("s7_2", "7.2 Inconsistencies between Documentation and Implementation"),
    ("s7_3", "7.3 Improvement Priorities"),
    ("sec8", "Limitations and Threats to Validity"),
    ("sec9", "Reproduction Instructions"),
    ("refs", "References"),
]


def norm(s):
    return re.sub(r"\s+", "", s)


def edge_print(html_path, out_pdf):
    url = "file:///" + quote(html_path.replace("\\", "/"), safe="/:")
    if os.path.exists(out_pdf):
        os.remove(out_pdf)
    profile = tempfile.mkdtemp(prefix="edge_report_en_")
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
                    if s.get("size", 0) >= 10.2:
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
    chapter_labels = {f"sec{i}": f"{i}. {t}" for i, t in enumerate(
        [t for k, t in HEADINGS if k.startswith("sec") and k in top_keys], start=1)}
    chapter_labels["refs"] = "References"
    outline = []
    for key, title in HEADINGS:
        level = 1 if key in top_keys else 2
        label = title
        if key.startswith("sec") and key in top_keys:
            label = key[3:] + ". " + title
        outline.append([level, label, pages[key] + 1])
    doc.set_toc(outline)
    doc.set_metadata({
        "title": "dsh-memo Retrieval Benchmark Report",
        "subject": "Ranking quality, topic delivery and runtime efficiency of 16 retrieval methods",
        "keywords": "dsh-memo, retrieval evaluation, BM25, dense retrieval, rank fusion",
        "creator": "dsh-memo retrieval evaluation pipeline",
    })
    for i in range(1, n):
        page = doc[i]
        w, h = page.rect.width, page.rect.height
        left, right = 48.2, w - 48.2
        page.insert_font(fontname="times_roman", fontfile=FONT)
        if i == 1:
            rt = "Abstract"
        elif i == 2:
            rt = "Contents"
        else:
            current = [item for item in top_pages if item[0] <= i]
            rt = chapter_labels[current[-1][1]] if current else "Technical Report"
        page.draw_line(fitz.Point(left, 38.2), fitz.Point(right, 38.2), color=light, width=0.4)
        page.insert_text(fitz.Point(left, 30.5), "dsh-memo Retrieval Benchmark Report", fontname="times_roman", fontsize=header_fs, color=gray)
        rt_w = font.text_length(rt, header_fs)
        page.insert_text(fitz.Point(right - rt_w, 30.5), rt, fontname="times_roman", fontsize=header_fs, color=gray)
        ft = f"— {i} —"
        ft_fs = 8.4
        ft_w = font.text_length(ft, ft_fs)
        page.insert_text(fitz.Point((w - ft_w) / 2, h - 28.5), ft, fontname="times_roman", fontsize=ft_fs, color=gray)
    add_toc_links(doc, pages)
    try:
        doc.subset_fonts()
    except Exception as e:
        print("subset_fonts skipped:", e)
    doc.save(out_pdf, garbage=4, deflate=True)
    doc.close()


def main():
    tmpdir = tempfile.mkdtemp(prefix="dsh_report_en_")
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