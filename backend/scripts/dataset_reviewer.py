from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.constants import CLARIFICATION_TEMPLATES, CODES_ORDER, REASON_TEMPLATES
from src.postprocess import compute_completeness_score, derive_clarity

st.set_page_config(
    page_title="NL2SQL Dataset Reviewer",
    layout="centered",
    initial_sidebar_state="collapsed",
)

DATA_DIR = PROJECT_ROOT / "data"
TABLE_PATTERN = re.compile(r"TABLE\s+([A-Za-z0-9_]+)\s*:\s*(.*?)(?=\s*\|\s*TABLE\s|$)", re.I)

DOMAIN_KEYWORDS: list[tuple[str, set[str]]] = [
    ("Управление персоналом (HR)", {"employees", "departments", "salaries", "staff", "positions"}),
    ("Электронная коммерция и продажи", {"orders", "customers", "products", "sales", "categories", "carts"}),
    ("Авиаперевозки и логистика", {"airlines", "airports", "flights", "passengers", "routes", "aircraft", "tickets"}),
    ("Медицина и клиника", {"doctors", "patients", "appointments", "diagnoses", "clinics"}),
    ("Финансы и платежи", {"accounts", "transactions", "payments", "invoices", "balances"}),
    ("Образование", {"students", "courses", "grades", "teachers", "enrollments"}),
    ("Гостиничный бизнес", {"hotels", "rooms", "bookings", "guests"}),
    ("Системный мониторинг и логи", {"events", "audit_logs", "alerts", "sessions", "logs", "users"}),
]

STATUS_OPTIONS = ["clear", "incomplete", "ambiguous"]


def list_dataset_files() -> list[Path]:
    if not DATA_DIR.exists():
        return []
    files = [file_path for file_path in sorted(DATA_DIR.glob("*.jsonl")) if file_path.name != "schemas.jsonl"]
    return sorted(files, key=lambda file_path: (file_path.name != "golden_test_172.jsonl", file_path.name))


def load_jsonl_records(file_path: Path) -> list[dict[str, Any]]:
    if not file_path.exists():
        return []
    with open(file_path, "r", encoding="utf-8") as source_file:
        return [json.loads(line) for line in source_file if line.strip()]


def save_jsonl_records(file_path: Path, records: list[dict[str, Any]]) -> None:
    file_path.parent.mkdir(parents=True, exist_ok=True)
    with open(file_path, "w", encoding="utf-8") as target_file:
        for record in records:
            target_file.write(json.dumps(record, ensure_ascii=False) + "\n")


def parse_schema_tables(schema_text: str) -> list[tuple[str, list[str]]]:
    parsed: list[tuple[str, list[str]]] = []
    for table_name, columns_block in TABLE_PATTERN.findall(schema_text):
        columns = [col.strip() for col in columns_block.split(",") if col.strip()]
        parsed.append((table_name.strip(), columns))
    return parsed


def infer_domain_name(tables: list[tuple[str, list[str]]]) -> str:
    table_names = {table_name.lower() for table_name, _ in tables}
    for domain_label, keywords in DOMAIN_KEYWORDS:
        if table_names & keywords:
            return domain_label
    if not tables:
        return "Схема не задана"
    return f"Общая предметная область ({', '.join(name for name, _ in tables)})"


def render_schema_description(schema_text: str) -> None:
    tables = parse_schema_tables(schema_text)
    st.markdown(f"**Предметная область:** {infer_domain_name(tables)}")
    if not tables:
        st.text(schema_text or "Пустая схема")
        return
    for table_name, columns in tables:
        columns_formatted = ", ".join(f"`{col}`" for col in columns)
        st.markdown(f"- **Таблица `{table_name}`:** {columns_formatted}")


def get_record_codes(record: dict[str, Any]) -> list[str]:
    if "expected_codes" in record:
        return list(record["expected_codes"])
    return list(record.get("codes", []))


def get_record_status(record: dict[str, Any]) -> str:
    return str(record.get("expected_status") or record.get("clarity") or "clear")


def apply_optional_fields(updated: dict[str, Any], schema_text: str, codes: list[str], status: str) -> None:
    if "db_schema" in updated:
        updated["db_schema"] = schema_text
    if "clarity" in updated:
        updated["clarity"] = status
    if "codes" in updated:
        updated["codes"] = codes
    if "completeness_score" in updated:
        updated["completeness_score"] = compute_completeness_score(codes)
    if "reasons" in updated:
        updated["reasons"] = [REASON_TEMPLATES[code] for code in codes if code in REASON_TEMPLATES]
    if "suggested_clarifications" in updated:
        updated["suggested_clarifications"] = [
            CLARIFICATION_TEMPLATES[code] for code in codes if code in CLARIFICATION_TEMPLATES
        ]


def apply_edits_to_record(
    record: dict[str, Any], question: str, schema_text: str, db_type: str, codes: list[str], status: str
) -> dict[str, Any]:
    updated = dict(record)
    updated["question"] = question.strip()
    updated["schema"] = schema_text.strip()
    updated["db_type"] = db_type.strip()
    updated["expected_status"] = status
    updated["expected_codes"] = codes
    apply_optional_fields(updated, schema_text.strip(), codes, status)
    return updated


def sanitize_target_filename(raw_name: str, fallback_name: str) -> Path:
    cleaned = raw_name.strip() or fallback_name
    if not cleaned.endswith(".jsonl"):
        cleaned = f"{cleaned}.jsonl"
    return DATA_DIR / Path(cleaned).name


def get_approved_map(target_path: Path, state_key: str) -> dict[str, dict[str, Any]]:
    if state_key not in st.session_state:
        existing = load_jsonl_records(target_path)
        st.session_state[state_key] = {str(item.get("id")): item for item in existing}
    return st.session_state[state_key]


def resolve_record_index(records: list[dict[str, Any]], approved_ids: set[str], file_key: str) -> int:
    index_key = f"reviewer_idx_{file_key}"
    if index_key not in st.session_state:
        first_unapproved = next((idx for idx, item in enumerate(records) if str(item.get("id")) not in approved_ids), 0)
        st.session_state[index_key] = first_unapproved
    return max(0, min(st.session_state[index_key], len(records) - 1))


def move_to_next_record(records: list[dict[str, Any]], approved_ids: set[str], current_index: int, file_key: str) -> None:
    for offset in range(1, len(records) + 1):
        candidate_index = (current_index + offset) % len(records)
        if str(records[candidate_index].get("id")) not in approved_ids:
            st.session_state[f"reviewer_idx_{file_key}"] = candidate_index
            return
    st.session_state[f"reviewer_idx_{file_key}"] = (current_index + 1) % len(records)


def render_progress_header(
    records: list[dict[str, Any]], approved_ids: set[str], current_index: int, target_path: Path, file_key: str
) -> None:
    total_count = len(records)
    approved_count = sum(1 for item in records if str(item.get("id")) in approved_ids)
    st.progress(approved_count / total_count if total_count else 0.0)
    st.caption(f"Одобрено: {approved_count} из {total_count} | Новый файл: {target_path.name}")
    selected_number = st.number_input(
        "Перейти к записи №:", min_value=1, max_value=total_count, value=current_index + 1, step=1
    )
    if selected_number - 1 != current_index:
        st.session_state[f"reviewer_idx_{file_key}"] = selected_number - 1
        st.rerun()


def render_record_editor(
    record: dict[str, Any], available_codes: list[str], record_uid: str
) -> tuple[str, str, str, list[str], str]:
    badge = "ОДОБРЕНО" if st.session_state.get(f"is_approved_{record_uid}") else "НА ПРОВЕРКЕ"
    st.markdown(f"#### Запись `{record.get('id', 'unknown')}` ({badge})")
    db_type = st.text_input("СУБД:", value=str(record.get("db_type", "postgresql")), key=f"db_{record_uid}")
    question = st.text_area("Запрос пользователя:", value=str(record.get("question", "")), height=90, key=f"q_{record_uid}")
    schema_text = str(record.get("db_schema") or record.get("schema", ""))
    st.markdown("##### Описание схемы БД:")
    render_schema_description(schema_text)
    with st.expander("Редактировать исходную DDL-схему"):
        schema_text = st.text_area("DDL-схема:", value=schema_text, height=90, key=f"sch_{record_uid}")
    legacy_codes = [code for code in get_record_codes(record) if code not in CODES_ORDER]
    if legacy_codes:
        st.warning(f"Обнаружены устаревшие коды: {legacy_codes}. Замените их на актуальные (7 классов).")
    codes = st.multiselect("Коды дефектов:", available_codes, default=get_record_codes(record), key=f"c_{record_uid}")
    default_status = get_record_status(record) if codes == get_record_codes(record) else derive_clarity(codes)
    status_index = STATUS_OPTIONS.index(default_status) if default_status in STATUS_OPTIONS else 0
    status = st.radio("Статус (метка):", STATUS_OPTIONS, index=status_index, horizontal=True, key=f"st_{record_uid}")
    return question, schema_text, db_type, codes, status


def handle_review_actions(
    records: list[dict[str, Any]],
    approved_map: dict[str, dict[str, Any]],
    target_path: Path,
    current_index: int,
    updated_record: dict[str, Any],
    file_key: str,
) -> None:
    if st.button("Одобрено", type="primary", use_container_width=True):
        approved_map[str(updated_record.get("id"))] = updated_record
        save_jsonl_records(target_path, list(approved_map.values()))
        move_to_next_record(records, set(approved_map.keys()), current_index, file_key)
        st.rerun()
    if st.button("Сохранить в новый файл", use_container_width=True):
        save_jsonl_records(target_path, list(approved_map.values()))
        st.success(f"Сохранено записей: {len(approved_map)} в файл {target_path.name}")
    if st.button("Пропустить (следующая запись)", use_container_width=True):
        st.session_state[f"reviewer_idx_{file_key}"] = (current_index + 1) % len(records)
        st.rerun()


def select_source_and_target() -> tuple[Path, Path] | None:
    dataset_files = list_dataset_files()
    if not dataset_files:
        st.error("В папке backend/data не найдено файлов датасета (*.jsonl).")
        return None
    file_names = [file_path.name for file_path in dataset_files]
    selected_name = st.selectbox("Файл датасета для проверки:", file_names, key="reviewer_selected_file")
    source_path = next(file_path for file_path in dataset_files if file_path.name == selected_name)
    default_output = f"{source_path.stem}_reviewed.jsonl"
    raw_output_name = st.text_input("Название нового файла для сохранения:", value=default_output, key=f"out_{source_path.stem}")
    return source_path, sanitize_target_filename(raw_output_name, default_output)


def main() -> None:
    paths = select_source_and_target()
    if paths is None:
        return
    source_path, target_path = paths
    records = load_jsonl_records(source_path)
    if not records:
        st.warning("Выбранный файл пуст.")
        return
    file_key = source_path.stem
    approved_map = get_approved_map(target_path, f"approved_map_{target_path.name}")
    current_index = resolve_record_index(records, set(approved_map.keys()), file_key)
    render_progress_header(records, set(approved_map.keys()), current_index, target_path, file_key)
    current_record = approved_map.get(str(records[current_index].get("id")), records[current_index])
    record_uid = f"{file_key}_{current_index}_{current_record.get('id', '')}"
    st.session_state[f"is_approved_{record_uid}"] = str(current_record.get("id")) in approved_map
    available_codes = list(dict.fromkeys(list(CODES_ORDER) + get_record_codes(current_record)))
    question, schema_text, db_type, codes, status = render_record_editor(current_record, available_codes, record_uid)
    updated_record = apply_edits_to_record(current_record, question, schema_text, db_type, codes, status)
    handle_review_actions(records, approved_map, target_path, current_index, updated_record, file_key)


if __name__ == "__main__":
    main()
