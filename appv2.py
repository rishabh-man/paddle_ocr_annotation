import copy
import json
import re
from datetime import datetime, timezone
from pathlib import Path

import fitz  # PyMuPDF
from PIL import Image, ImageDraw, ImageFont
import streamlit as st

DOCS_ROOT = Path("/Users/rishabh/Documents/paddle_vl_testing/documents")
GOLDEN_ROOT = Path("/Users/rishabh/Documents/paddle_vl_testing/golden_dataset")
PDF_ROOT = Path("/Users/rishabh/Downloads/bidder_documents")
READER_REL_PATH = Path("readers/paddleocr-vl/layout")

DEFAULT_LABELS = [
    "text",
    "paragraph_title",
    "header",
    "footer",
    "footer_image",
    "image",
    "number",
    "table",
]

LABEL_COLORS = {
    "text": "#1f77b4",
    "paragraph_title": "#d95f02",
    "header": "#7570b3",
    "footer": "#e7298a",
    "footer_image": "#e7298a",
    "image": "#2ca02c",
    "number": "#666666",
    "table": "#e6ab02",
}
DEFAULT_COLOR = "#008080"


def normalize_name(value: str) -> str:
    """Remove non-alphanumeric characters and uppercase for fuzzy PDF matching."""
    return re.sub(r"[^A-Z0-9]", "", value.upper())


def get_golden_path(orig_json_path: Path) -> Path:
    """Map an original layout JSON path into GOLDEN_ROOT."""
    rel = orig_json_path.relative_to(DOCS_ROOT)
    return GOLDEN_ROOT / rel


@st.cache_data(show_spinner=False)
def discover_documents(docs_root: Path, pdf_root: Path) -> list[dict]:
    """Find all PUR* / <bid_folder> / readers / paddleocr-vl / layout directories."""
    if not docs_root.exists():
        return []

    pdf_candidates: list[Path] = []
    if pdf_root.exists():
        pdf_candidates = [p for p in pdf_root.rglob("*") if p.is_file() and p.suffix.lower() == ".pdf"]

    records = []
    for pur_dir in sorted(docs_root.iterdir()):
        if not pur_dir.is_dir() or not pur_dir.name.upper().startswith("PUR"):
            continue

        for bid_dir in sorted(pur_dir.iterdir()):
            if not bid_dir.is_dir():
                continue

            layout_dir = bid_dir / READER_REL_PATH
            if not layout_dir.exists() or not layout_dir.is_dir():
                continue

            json_files = sorted(layout_dir.glob("*.json"), key=lambda p: p.stem)
            if not json_files:
                continue

            matched_pdf = find_matching_pdf(pur_dir.name, bid_dir.name, pdf_candidates)
            records.append(
                {
                    "id": f"{pur_dir.name} / {bid_dir.name}",
                    "tender_no": pur_dir.name,
                    "bid_folder": bid_dir.name,
                    "layout_dir": str(layout_dir),
                    "json_files": [str(p) for p in json_files],
                    "pdf_path": str(matched_pdf) if matched_pdf else None,
                }
            )

    return records


def find_matching_pdf(tender_no: str, bid_folder: str, pdf_candidates: list[Path]) -> Path | None:
    """Match bid_folder (e.g. guwahati-industrial -> GUWAHATIINDUSTRIAL) to a PDF."""
    target_norm = normalize_name(bid_folder)
    if not target_norm:
        return None

    exact_matches = [p for p in pdf_candidates if normalize_name(p.stem) == target_norm]
    if not exact_matches:
        exact_matches = [p for p in pdf_candidates if target_norm in normalize_name(p.stem)]

    if not exact_matches:
        return None

    tender_norm = normalize_name(tender_no)
    for candidate in exact_matches:
        if tender_norm and tender_norm in normalize_name(str(candidate)):
            return candidate

    return exact_matches[0]


def parse_page_number(json_path: Path, payload: dict) -> int:
    """Extract 1-based page index from JSON 'page' field or filename stem."""
    if isinstance(payload.get("page"), int) and payload["page"] > 0:
        return payload["page"]
    digits = re.findall(r"\d+", json_path.stem)
    return int(digits[-1]) if digits else 1


def rows_to_simple_table(raw_text: str) -> list[dict[str, str]]:
    """Convert pipe-delimited text into flat rows with simple columns."""
    lines = [line.strip() for line in (raw_text or "").splitlines() if line.strip()]
    parsed: list[dict[str, str]] = []
    headers: list[str] | None = None

    for line in lines:
        if "|" not in line:
            continue
        stripped = line.strip("|").strip()
        if not stripped or all(ch in "-:| " for ch in stripped):
            continue

        cells = [c.strip() for c in line.strip("|").split("|")]
        if not cells:
            continue

        upper_cells = " ".join(c.upper() for c in cells)
        if headers is None and (
            "SN" in upper_cells or "DESCRIPTION" in upper_cells or "CONFIRMATION" in upper_cells
        ):
            headers = [c or f"Column {i + 1}" for i, c in enumerate(cells)]
            continue

        cols = headers or [f"Column {i + 1}" for i in range(len(cells))]
        while len(cols) < len(cells):
            cols.append(f"Column {len(cols) + 1}")

        parsed.append({cols[i]: cells[i] for i in range(len(cells))})

    return parsed


def build_edited_payload(
    base_payload: dict,
    edited_rows: list[dict],
    reviewer: str,
    qa_notes: str,
) -> dict:
    """Apply QA edits to block text and label while preserving original metadata."""
    updated = copy.deepcopy(base_payload)
    blocks = updated.get("blocks") or []

    edit_by_id = {str(r["ID"]): r for r in edited_rows if r.get("ID")}

    for block in blocks:
        bid = str(block.get("id", ""))
        if bid in edit_by_id:
            row = edit_by_id[bid]
            new_label = str(row.get("Label") or block.get("label") or "text").strip()
            new_text = row.get("Text") if row.get("Text") is not None else ""
            block["label"] = new_label
            block["text"] = str(new_text)

    # Rebuild top-level 'text' in reading order for non-empty text blocks
    ordered_blocks = sorted(
        [b for b in blocks if (b.get("text") or "").strip()],
        key=lambda b: (b.get("order") is None, b.get("order") if b.get("order") is not None else 10**9),
    )
    updated["text"] = "\n".join(b["text"].strip() for b in ordered_blocks) + ("\n" if ordered_blocks else "")

    updated["golden_qa"] = {
        "reviewer": reviewer.strip() or "anonymous",
        "notes": qa_notes.strip(),
        "updated_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_path": str(base_payload.get("_source_path", "")),
    }
    updated.pop("_source_path", None)
    return updated


def render_annotated_page(
    pdf_doc: fitz.Document | None,
    page_num: int,
    payload: dict,
    dpi: int = 150,
    show_labels: bool = True,
    show_order: bool = True,
    selected_labels: set[str] | None = None,
) -> tuple[Image.Image, list[dict]]:
    """Render a PDF page and draw bounding boxes from JSON blocks / layout_boxes."""
    blocks = payload.get("blocks") or []
    layout_boxes = payload.get("layout_boxes") or []

    score_map = {}
    for lb in layout_boxes:
        bbox = lb.get("bbox")
        if bbox and len(bbox) == 4:
            score_map[tuple(round(float(v), 2) for v in bbox)] = lb.get("score")

    if pdf_doc is not None and 1 <= page_num <= len(pdf_doc):
        page = pdf_doc[page_num - 1]
        zoom = dpi / 72.0
        pix = page.get_pixmap(matrix=fitz.Matrix(zoom, zoom), alpha=False)
        img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
        scale_x = pix.width / page.rect.width
        scale_y = pix.height / page.rect.height
    else:
        img_meta = payload.get("image") or {}
        w = int(img_meta.get("width_px") or 1200)
        h = int(img_meta.get("height_px") or 1600)
        img = Image.new("RGB", (w, h), color="#f8f9fa")
        scale_x = w / 595.0
        scale_y = h / 842.0

    draw = ImageDraw.Draw(img)
    font = load_annotation_font(dpi)
    box_width = max(3, int(round(dpi / 50)))
    pad_x = max(6, int(round(font.size * 0.35)))
    pad_y = max(4, int(round(font.size * 0.25)))

    items_to_draw = blocks if blocks else layout_boxes
    annotations_summary = []

    for idx, item in enumerate(items_to_draw, start=1):
        bbox = item.get("bbox")
        if not bbox or len(bbox) != 4:
            continue

        label = item.get("label") or "unknown"
        if selected_labels is not None and label not in selected_labels:
            continue

        x0 = float(bbox[0]) * scale_x
        y0 = float(bbox[1]) * scale_y
        x1 = float(bbox[2]) * scale_x
        y1 = float(bbox[3]) * scale_y

        color = LABEL_COLORS.get(label, DEFAULT_COLOR)
        draw.rectangle([x0, y0, x1, y1], outline=color, width=3)

        tag_parts = []
        if show_order:
            order_val = item.get("order")
            tag_parts.append(f"#{order_val if order_val is not None else idx}")
        if show_labels:
            tag_parts.append(label)

        tag_text = " ".join(tag_parts)
        if tag_text:
            text_bbox = draw.textbbox((0, 0), tag_text, font=font)
            tw = text_bbox[2] - text_bbox[0]
            th = text_bbox[3] - text_bbox[1]
            tag_w = tw + pad_x * 2
            tag_h = th + pad_y * 2
            tag_x0 = max(0.0, x0)
            tag_y0 = max(0.0, y0 - tag_h - 4)
            draw.rectangle(
                [tag_x0, tag_y0, tag_x0 + tag_w, tag_y0 + tag_h],
                fill=color,
            )
            draw.text(
                (tag_x0 + pad_x, tag_y0 + pad_y - text_bbox[1]),
                tag_text,
                fill="white",
                font=font,
            )
        bbox_key = tuple(round(float(v), 2) for v in bbox)
        annotations_summary.append(
            {
                "id": item.get("id", f"box_{idx}"),
                "order": item.get("order"),
                "label": label,
                "score": item.get("score", score_map.get(bbox_key)),
                "text": item.get("text") or "",
                "bbox": bbox,
            }
        )

    return img, annotations_summary


def main() -> None:
    st.set_page_config(page_title="Golden Dataset QA Annotator", layout="wide")
    st.title("Golden Dataset QA Annotator")

    records = discover_documents(DOCS_ROOT, PDF_ROOT)
    if not records:
        st.error(f"No `PUR*` documents with JSON files found under `{DOCS_ROOT}`.")
        return

    with st.sidebar:
        st.header("QA Reviewer")
        reviewer_name = st.text_input("Reviewer Name / ID", value="")

        st.divider()
        st.header("Document Selection")
        doc_labels = [r["id"] for r in records]
        selected_id = st.selectbox("Select Document", options=doc_labels)
        selected_doc = next(r for r in records if r["id"] == selected_id)

        st.divider()
        st.header("Display Settings")
        dpi = st.slider("Render DPI", min_value=72, max_value=250, value=150, step=25)
        show_labels = st.checkbox("Show block labels", value=True)
        show_order = st.checkbox("Show reading order", value=True)
        view_mode = st.radio(
            "Page Display Mode",
            options=["Single Page", "All JSON Pages"],
            index=0,
        )

    page_entries = []
    all_labels = set(DEFAULT_LABELS)

    for jf_str in selected_doc["json_files"]:
        orig_path = Path(jf_str)
        golden_path = get_golden_path(orig_path)

        source_path = golden_path if golden_path.exists() else orig_path
        is_golden_saved = golden_path.exists()

        with source_path.open("r", encoding="utf-8") as f:
            payload = json.load(f)
        payload["_source_path"] = str(orig_path)

        page_num = parse_page_number(orig_path, payload)
        for b in payload.get("blocks") or []:
            if b.get("label"):
                all_labels.add(b["label"])
        for lb in payload.get("layout_boxes") or []:
            if lb.get("label"):
                all_labels.add(lb["label"])

        page_entries.append((page_num, orig_path, golden_path, is_golden_saved, payload))

    page_entries.sort(key=lambda x: x[0])

    with st.sidebar:
        selected_labels = set(
            st.multiselect(
                "Filter Labels",
                options=sorted(all_labels),
                default=sorted(all_labels),
            )
        )
        st.caption(f"Golden output root: `{GOLDEN_ROOT}`")

    pdf_doc = None
    if selected_doc["pdf_path"]:
        pdf_doc = fitz.open(selected_doc["pdf_path"])
        saved_count = sum(1 for item in page_entries if item[3])
        st.caption(
            f"**Tender:** `{selected_doc['tender_no']}` | "
            f"**Bid:** `{selected_doc['bid_folder']}` | "
            f"**PDF:** `{Path(selected_doc['pdf_path']).name}` | "
            f"**Golden Saved:** {saved_count}/{len(page_entries)} pages"
        )
    else:
        st.warning(
            f"Matching PDF not found in `{PDF_ROOT}` for `{selected_doc['bid_folder']}`. "
            "Rendering annotations on a blank canvas."
        )

    if view_mode == "Single Page":
        page_options = [p[0] for p in page_entries]
        chosen_page = st.select_slider(
            "Select Page (JSON available)",
            options=page_options,
            value=page_options[0],
        )
        target_entry = next(entry for entry in page_entries if entry[0] == chosen_page)
        render_page_panel(
            pdf_doc=pdf_doc,
            page_num=target_entry[0],
            orig_path=target_entry[1],
            golden_path=target_entry[2],
            is_golden_saved=target_entry[3],
            payload=target_entry[4],
            label_options=sorted(all_labels),
            reviewer_name=reviewer_name,
            dpi=dpi,
            show_labels=show_labels,
            show_order=show_order,
            selected_labels=selected_labels,
        )
    else:
        for page_num, orig_path, golden_path, is_golden_saved, payload in page_entries:
            with st.container(border=True):
                render_page_panel(
                    pdf_doc=pdf_doc,
                    page_num=page_num,
                    orig_path=orig_path,
                    golden_path=golden_path,
                    is_golden_saved=is_golden_saved,
                    payload=payload,
                    label_options=sorted(all_labels),
                    reviewer_name=reviewer_name,
                    dpi=dpi,
                    show_labels=show_labels,
                    show_order=show_order,
                    selected_labels=selected_labels,
                )

    if pdf_doc is not None:
        pdf_doc.close()


def load_annotation_font(dpi: int) -> ImageFont.ImageFont:
    """Load a scalable TrueType font sized to the rendered page DPI."""
    font_size = max(14, int(round(dpi * 0.12)))
    font_candidates = [
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
        "/Library/Fonts/Arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    ]
    for path in font_candidates:
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size=font_size)
            except OSError:
                continue
    return ImageFont.load_default()


def render_page_panel(
    pdf_doc: fitz.Document | None,
    page_num: int,
    orig_path: Path,
    golden_path: Path,
    is_golden_saved: bool,
    payload: dict,
    label_options: list[str],
    reviewer_name: str,
    dpi: int,
    show_labels: bool,
    show_order: bool,
    selected_labels: set[str],
) -> None:
    annotated_img, summary = render_annotated_page(
        pdf_doc=pdf_doc,
        page_num=page_num,
        payload=payload,
        dpi=dpi,
        show_labels=show_labels,
        show_order=show_order,
        selected_labels=selected_labels,
    )

    col_img, col_panel = st.columns([4, 8], gap="medium")

    with col_img:
        status_badge = "Saved in Golden Dataset" if is_golden_saved else "Original (Unsaved to Golden)"
        st.subheader(f"Page {page_num} (`{orig_path.name}`)")
        st.caption(f"Status: **{status_badge}**")
        st.image(annotated_img, width="stretch")

    with col_panel:
        st.subheader("QA Editor (Edit Text or Label)")

        editable_rows = []
        table_blocks = []

        for row in summary:
            if row["label"] == "table" or "|" in row["text"]:
                parsed_tbl = rows_to_simple_table(row["text"])
                if parsed_tbl:
                    table_blocks.append((row["id"], row["label"], parsed_tbl))

            editable_rows.append(
                {
                    "ID": row["id"],
                    "Order": row["order"],
                    "Label": row["label"],
                    "Text": row["text"],
                }
            )

        for tbl_id, tbl_label, tbl_rows in table_blocks:
            st.markdown(f"**Table (`{tbl_id}` · `{tbl_label}`)**")
            st.dataframe(tbl_rows, width="stretch", hide_index=True)

        if editable_rows:
            edited_df = st.data_editor(
                editable_rows,
                width="stretch",
                hide_index=True,
                num_rows="fixed",
                disabled=["ID", "Order"],
                column_config={
                    "ID": st.column_config.TextColumn("ID", width="small"),
                    "Order": st.column_config.NumberColumn("Order", width="small"),
                    "Label": st.column_config.SelectboxColumn(
                        "Label",
                        options=label_options,
                        required=True,
                        width="medium",
                    ),
                    "Text": st.column_config.TextColumn("Text", width="large"),
                },
                key=f"editor_{orig_path}_{page_num}",
            )
            edited_list = edited_df.to_dict(orient="records") if hasattr(edited_df, "to_dict") else list(edited_df)
        else:
            edited_list = []
            st.info("No blocks match the current label filter on this page.")

        qa_notes = st.text_input(
            "QA Notes (optional)",
            value=(payload.get("golden_qa") or {}).get("notes", ""),
            key=f"notes_{orig_path}_{page_num}",
        )

        save_col, info_col = st.columns([2, 6])
        with save_col:
            if st.button("Save Golden JSON", type="primary", key=f"save_{orig_path}_{page_num}"):
                final_payload = build_edited_payload(
                    base_payload=payload,
                    edited_rows=edited_list,
                    reviewer=reviewer_name,
                    qa_notes=qa_notes,
                )
                golden_path.parent.mkdir(parents=True, exist_ok=True)
                with golden_path.open("w", encoding="utf-8") as f:
                    json.dump(final_payload, f, indent=1, ensure_ascii=False)
                st.success(f"Saved to `{golden_path}`")
                st.rerun()

        with info_col:
            st.caption(f"Target file: `{golden_path}`")

        with st.expander("Raw JSON"):
            st.json(payload)


if __name__ == "__main__":
    main()