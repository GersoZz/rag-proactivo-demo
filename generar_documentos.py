"""Genera los documentos de la base de prueba (PDF, Word o texto) desde fuentes Markdown simples.

Cada fuente en documentos-demo/fuentes/*.md empieza con una cabecera:

    ---
    archivo: estatuto.pdf          (extensión .pdf, .docx o .txt)
    titulo: Estatuto del Developers Student Circle - UNCI
    pie: Estatuto DSC UNCI         (texto del pie de página, opcional)
    ---

Sintaxis del cuerpo (una línea en blanco separa párrafos):
    # Título          ## Sección          ### Subsección
    - viñeta          | celda | celda |  (la primera fila es encabezado; |---| se ignora)
    **negrita** dentro de una línea
    <<<pagina>>>      salto de página explícito

Los saltos son explícitos para que el número de página de cada dato se conozca de antemano
(la lista de juicios usa esos números). El script comprueba que el PDF tenga tantas páginas
como saltos + 1 y avisa si una página parece demasiado larga para caber.

Uso:
    python generar_documentos.py                 # todas las fuentes
    python generar_documentos.py estatuto acta   # solo las que contengan esas palabras
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

RAIZ = Path(__file__).parent / "documentos-demo"
FUENTES = RAIZ / "fuentes"
SALTO = "<<<pagina>>>"
MAX_PALABRAS_PAGINA = 420  # aproximado para A4, 11 pt, márgenes de 2.5 cm


# ---------------------------------------------------------------- lectura de la fuente

def leer_fuente(p: Path):
    texto = p.read_text(encoding="utf-8")
    m = re.match(r"---\n(.*?)\n---\n", texto, re.S)
    if not m:
        raise SystemExit(f"{p.name}: falta la cabecera ---")
    meta = dict(l.split(":", 1) for l in m.group(1).splitlines() if ":" in l)
    meta = {k.strip(): v.strip() for k, v in meta.items()}
    paginas = [bloques(t) for t in texto[m.end():].split(SALTO)]
    return meta, paginas


def bloques(texto: str):
    """Convierte el texto de una página en una lista de (tipo, contenido)."""
    out, parrafo, tabla = [], [], []

    def cerrar():
        if parrafo:
            out.append(("p", " ".join(parrafo)))
            parrafo.clear()
        if tabla:
            out.append(("tabla", [r[:] for r in tabla]))
            tabla.clear()

    for linea in texto.strip().splitlines():
        s = linea.strip()
        if not s:
            cerrar()
        elif s.startswith("|"):
            if parrafo:
                out.append(("p", " ".join(parrafo)))
                parrafo.clear()
            if not re.fullmatch(r"\|[\s:\-|]+\|", s):
                tabla.append([c.strip() for c in s.strip("|").split("|")])
        elif s.startswith("#"):
            cerrar()
            nivel = len(s) - len(s.lstrip("#"))
            out.append((f"h{nivel}", s[nivel:].strip()))
        elif s.startswith("- "):
            cerrar()
            out.append(("li", s[2:].strip()))
        elif re.match(r"\d+\. ", s):  # paso numerado: un párrafo propio, con su número
            cerrar()
            out.append(("p", s))
        else:
            if tabla:
                cerrar()
            parrafo.append(s)
    cerrar()
    return out


def palabras(pagina) -> int:
    n = 0
    for tipo, c in pagina:
        if tipo == "tabla":
            n += sum(len(x.split()) + 2 for fila in c for x in fila)  # las tablas ocupan más
        else:
            n += len(c.split())
    return n


def plano(s: str) -> str:
    return s.replace("**", "")


# ---------------------------------------------------------------- PDF

def a_pdf(meta, paginas, destino: Path):
    from reportlab.lib import colors
    from reportlab.lib.enums import TA_JUSTIFY
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import cm
    from reportlab.platypus import (ListFlowable, ListItem, PageBreak, Paragraph,
                                    SimpleDocTemplate, Spacer, Table, TableStyle)

    base = getSampleStyleSheet()
    est = {
        "h1": ParagraphStyle("h1", parent=base["Title"], fontSize=17, spaceAfter=12),
        "h2": ParagraphStyle("h2", parent=base["Heading2"], fontSize=13, spaceBefore=8, spaceAfter=5),
        "h3": ParagraphStyle("h3", parent=base["Heading3"], fontSize=11, spaceBefore=6, spaceAfter=3),
        "p": ParagraphStyle("p", parent=base["BodyText"], fontSize=10.5, leading=14, alignment=TA_JUSTIFY, spaceAfter=5),
        "celda": ParagraphStyle("celda", parent=base["BodyText"], fontSize=9.5, leading=12),
    }

    def rl(s):  # **negrita** -> <b>
        s = s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        return re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", s)

    historia = []
    for i, pagina in enumerate(paginas):
        if i:
            historia.append(PageBreak())
        lista = []
        for tipo, c in pagina:
            if tipo != "li" and lista:
                historia.append(ListFlowable(lista, bulletType="bullet", leftIndent=14))
                lista = []
            if tipo == "li":
                lista.append(ListItem(Paragraph(rl(c), est["p"])))
            elif tipo == "tabla":
                datos = [[Paragraph(rl(x), est["celda"]) for x in fila] for fila in c]
                t = Table(datos, repeatRows=1, hAlign="LEFT",
                          colWidths=[(A4[0] - 5 * cm) / len(c[0])] * len(c[0]))
                t.setStyle(TableStyle([
                    ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#dde4ee")),
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ]))
                historia += [t, Spacer(1, 6)]
            else:
                historia.append(Paragraph(rl(c), est.get(tipo, est["p"])))
        if lista:
            historia.append(ListFlowable(lista, bulletType="bullet", leftIndent=14))

    pie = meta.get("pie", meta.get("titulo", ""))

    def decorar(canvas, doc):
        canvas.saveState()
        canvas.setFont("Helvetica", 8.5)
        canvas.setFillColor(colors.grey)
        canvas.drawString(2.5 * cm, 1.5 * cm, pie)
        canvas.drawRightString(A4[0] - 2.5 * cm, 1.5 * cm, f"Página {doc.page}")
        canvas.restoreState()

    doc = SimpleDocTemplate(str(destino), pagesize=A4, title=meta.get("titulo", ""),
                            author="Developers Student Circle - UNCI",
                            leftMargin=2.5 * cm, rightMargin=2.5 * cm, topMargin=2.3 * cm, bottomMargin=2.3 * cm)
    doc.build(historia, onFirstPage=decorar, onLaterPages=decorar)


# ---------------------------------------------------------------- Word

def a_docx(meta, paginas, destino: Path):
    from docx import Document
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    from docx.shared import Cm, Pt

    doc = Document()
    sec = doc.sections[0]
    sec.page_height, sec.page_width = Cm(29.7), Cm(21.0)
    sec.left_margin = sec.right_margin = Cm(2.5)
    sec.top_margin = sec.bottom_margin = Cm(2.3)
    doc.styles["Normal"].font.name = "Calibri"
    doc.styles["Normal"].font.size = Pt(11)
    doc.styles["Title"].font.size = Pt(20)
    doc.core_properties.title = meta.get("titulo", "")
    doc.core_properties.author = "Developers Student Circle - UNCI"

    # pie: texto + número de página (campo PAGE)
    pp = sec.footer.paragraphs[0]
    pp.text = meta.get("pie", meta.get("titulo", "")) + "    —    Página "
    r = pp.add_run()
    for tag, txt in (("begin", None), (None, "PAGE"), ("end", None)):
        if tag:
            e = OxmlElement("w:fldChar")
            e.set(qn("w:fldCharType"), tag)
        else:
            e = OxmlElement("w:instrText")
            e.set(qn("xml:space"), "preserve")
            e.text = txt
        r._r.append(e)
    for run in pp.runs:
        run.font.size = Pt(8.5)

    def con_negrita(par, s):
        for i, trozo in enumerate(re.split(r"\*\*(.+?)\*\*", s)):
            if trozo:
                par.add_run(trozo).bold = bool(i % 2)

    for i, pagina in enumerate(paginas):
        if i:
            doc.add_page_break()
        for tipo, c in pagina:
            if tipo in ("h1", "h2", "h3"):
                h = doc.add_heading(plano(c), level={"h1": 0, "h2": 1, "h3": 2}[tipo])
                if tipo == "h1":
                    h.alignment = WD_ALIGN_PARAGRAPH.CENTER
            elif tipo == "li":
                con_negrita(doc.add_paragraph(style="List Bullet"), c)
            elif tipo == "tabla":
                t = doc.add_table(rows=len(c), cols=len(c[0]))
                t.style = "Table Grid"
                for f, fila in enumerate(c):
                    for k, x in enumerate(fila):
                        celda = t.cell(f, k)
                        celda.text = ""
                        con_negrita(celda.paragraphs[0], f"**{x}**" if f == 0 and x else x)
                        for run in celda.paragraphs[0].runs:
                            run.font.size = Pt(10)
                        celda.paragraphs[0].paragraph_format.space_after = Pt(0)
                doc.add_paragraph().paragraph_format.space_after = Pt(0)
            else:
                par = doc.add_paragraph()
                par.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
                con_negrita(par, c)
    doc.save(destino)


# ---------------------------------------------------------------- texto plano

def a_txt(meta, paginas, destino: Path):
    """Texto plano: las páginas se separan con un salto de página (\\f), como en un .txt exportado."""
    trozos = []
    for pagina in paginas:
        lineas = []
        for tipo, c in pagina:
            if tipo == "tabla":
                lineas += [" | ".join(plano(x) for x in f) for f in c] + [""]
                continue
            c = plano(c)
            if tipo == "h1":
                lineas += [c.upper(), "=" * len(c), ""]
            elif tipo in ("h2", "h3"):
                lineas += ["", c, "-" * len(c)]
            elif tipo == "li":
                lineas.append(f"  - {c}")
            else:
                lineas += [c, ""]
        trozos.append("\n".join(lineas).strip() + "\n")
    destino.write_text("\f\n".join(trozos), encoding="utf-8", newline="\n")  # LF también en Windows


# ---------------------------------------------------------------- principal

def main():
    filtros = [a.lower() for a in sys.argv[1:]]
    fuentes = sorted(FUENTES.glob("*.md"))
    if filtros:
        fuentes = [f for f in fuentes if any(x in f.stem.lower() for x in filtros)]
    if not fuentes:
        raise SystemExit("No hay fuentes que coincidan.")
    from pypdf import PdfReader

    for f in fuentes:
        meta, paginas = leer_fuente(f)
        destino = RAIZ / meta["archivo"]
        ext = destino.suffix.lower()
        {".pdf": a_pdf, ".docx": a_docx, ".txt": a_txt}[ext](meta, paginas, destino)
        largas = [(i + 1, palabras(p)) for i, p in enumerate(paginas) if palabras(p) > MAX_PALABRAS_PAGINA]
        aviso = ""
        if ext == ".pdf":
            n = len(PdfReader(destino).pages)
            if n != len(paginas):
                aviso = f"  ¡ATENCIÓN! el PDF tiene {n} páginas y la fuente {len(paginas)}: alguna página se desbordó"
        if largas:
            aviso += f"  ¡páginas quizá demasiado largas!: {largas}"
        total = sum(palabras(p) for p in paginas)
        print(f"{destino.name:45s} {len(paginas):2d} págs. · ~{total:5d} palabras{aviso}")


if __name__ == "__main__":
    main()
