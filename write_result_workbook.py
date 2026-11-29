"""Write only the issued workbook's answer cells and verify the result on reopening."""

import argparse
from copy import copy
import csv
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import re
from zipfile import ZipFile

from openpyxl import load_workbook

TEMPLATE_SHA = "ef5b17b604293f2ddc2f4afbcd9dfcbc65b6441e10c9bb7138806a6f4a4a7cb1"
SHEET = "xl/worksheets/sheet1.xml"
CELL = rb"([B-M](?:[7-9]|[1-4][0-9]|5[0-4]))"
EMPTY = re.compile(rb'(<c r="' + CELL + rb'" s="\d+" t="n")(\s*)/>')
FILLED = re.compile(rb'(<c r="' + CELL + rb'" s="\d+" t="n")><v>([0-7])</v></c>')


def digest(payload):
    return sha256(payload).hexdigest()


def read_predictions(path):
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        subjects = [f"S{i}" for i in range(1, 13)]
        assert reader.fieldnames == ["taskID", *subjects]
        tasks = {}
        for record in reader:
            key = int(record["taskID"])
            assert key not in tasks and None not in record
            assert all(record[subject] in "01234567" and len(record[subject]) == 1
                       for subject in subjects)
            tasks[key] = {subject: int(record[subject]) for subject in subjects}
    assert set(tasks) == set(range(48))
    return tasks


def answer_cells(workbook, tasks):
    sheet = workbook.active
    assert workbook.sheetnames == ["Sheet1"] and sheet.protection.sheet
    assert [sheet.cell(6, c).value for c in range(2, 14)] == [f"S{i}" for i in range(1, 13)]
    assert [sheet.cell(r, 1).value for r in range(7, 55)] == list(range(48))
    values = {}
    for row in sheet["B7:M54"]:
        for cell in row:
            assert cell.value is None and not cell.protection.locked
            task = sheet.cell(cell.row, 1).value
            subject = sheet.cell(6, cell.column).value
            values[cell.coordinate] = tasks[task][subject]
    assert len(values) == 576
    return values


def build_verified(source, values):
    spacing = {}
    written = {}
    with ZipFile(BytesIO(source)) as original:
        raw = original.read(SHEET)

        def fill(match):
            address = match[2].decode()
            assert address not in spacing
            spacing[address] = match[3]
            return match[1] + f"><v>{values[address]}</v></c>".encode()

        edited, count = EMPTY.subn(fill, raw)
        assert count == 576 and set(spacing) == set(values)

        def reverse(match):
            address = match[2].decode()
            assert address not in written
            written[address] = int(match[3])
            return match[1] + spacing[address] + b"/>"

        assert FILLED.sub(reverse, edited) == raw and written == values
        buffer = BytesIO()
        with ZipFile(buffer, "w") as output:
            output.comment = original.comment
            for member in original.infolist():
                content = edited if member.filename == SHEET else original.read(member)
                output.writestr(copy(member), content)
        payload = buffer.getvalue()
        with ZipFile(BytesIO(payload)) as output:
            assert output.testzip() is None and output.namelist() == original.namelist()
            assert output.comment == original.comment
            for name in original.namelist():
                assert output.read(name) == (edited if name == SHEET else original.read(name))
    return payload


def main():
    parser = argparse.ArgumentParser(description="Write 003 predictions into the issued workbook")
    parser.add_argument("--template", required=True, type=Path)
    parser.add_argument("--predictions", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    args = parser.parse_args()
    source = args.template.read_bytes()
    if digest(source) != TEMPLATE_SHA:
        raise ValueError("Use the original, unfilled workbook issued for this team and run")
    original = load_workbook(BytesIO(source))
    values = answer_cells(original, read_predictions(args.predictions))
    payload = build_verified(source, values)
    reopened = load_workbook(BytesIO(payload))
    assert reopened.active.protection == original.active.protection
    for address, value in values.items():
        cell = reopened.active[address]
        assert type(cell.value) is int and cell.value == value and not cell.protection.locked
    assert args.template.read_bytes() == source
    args.out_dir.mkdir(parents=True, exist_ok=True)
    target = args.out_dir / args.template.name
    with target.open("xb") as stream:
        stream.write(payload)
    print(f"Written {len(values)} cells to {target.name}")


if __name__ == "__main__":
    main()
