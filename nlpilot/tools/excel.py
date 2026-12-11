"""Excel tool family (openpyxl). Every write snapshots the file first so a plan can be rolled back."""
from __future__ import annotations

import shutil
from pathlib import Path

from openpyxl import Workbook, load_workbook
from openpyxl.utils import get_column_letter

from ..catalog import Param, ToolSpec

_SNAP = ".nlpilot_snapshots"


def _path(workdir: str, file: str) -> Path:
    p = (Path(workdir) / file).resolve()
    if Path(workdir).resolve() not in p.parents and p != Path(workdir).resolve():
        raise PermissionError("file outside the work directory")
    if p.suffix.lower() != ".xlsx":
        raise ValueError("only .xlsx files are supported")
    return p


def _snapshot(p: Path) -> str | None:
    if not p.exists():
        return None
    d = p.parent / _SNAP
    d.mkdir(exist_ok=True)
    n = len(list(d.glob(p.stem + ".*.xlsx")))
    dst = d / f"{p.stem}.{n}.xlsx"
    shutil.copy(p, dst)
    return str(dst)


def _header(ws) -> list[str]:
    return [str(c.value) if c.value is not None else "" for c in ws[1]]


def _col_index(ws, column: str) -> int:
    h = [x.lower() for x in _header(ws)]
    if column.lower() not in h:
        raise KeyError(f"column '{column}' not found; available: {_header(ws)}")
    return h.index(column.lower()) + 1


def specs(workdir: str) -> list[ToolSpec]:
    def create_workbook(file: str, columns: list) -> dict:
        p = _path(workdir, file)
        if p.exists():
            raise FileExistsError(f"{file} already exists")
        wb = Workbook()
        wb.active.append([str(c) for c in columns])
        wb.save(p)
        return {"created": file, "columns": columns}

    def delete_workbook(file: str, snapshot: str | None = None) -> dict:
        p = _path(workdir, file)
        if snapshot:
            shutil.copy(snapshot, p)
            return {"restored": file}
        p.unlink(missing_ok=True)
        return {"deleted": file}

    def list_sheets(file: str) -> dict:
        wb = load_workbook(_path(workdir, file), read_only=True)
        return {"sheets": wb.sheetnames}

    def read_rows(file: str, limit: int = 20) -> dict:
        ws = load_workbook(_path(workdir, file), data_only=True).active
        total = ws.max_row - 1
        rows = [list(r) for r in ws.iter_rows(min_row=2, max_row=min(ws.max_row, 1 + int(limit)), values_only=True)]
        return {"columns": _header(ws), "rows": rows, "total_rows": total}

    def append_row(file: str, values: list) -> dict:
        p = _path(workdir, file)
        snap = _snapshot(p)
        wb = load_workbook(p)
        ws = wb.active
        if len(values) != len(_header(ws)):
            raise ValueError(f"expected {len(_header(ws))} values, got {len(values)}")
        ws.append(values)
        wb.save(p)
        return {"appended": values, "row": ws.max_row, "snapshot": snap}

    def add_formula_column(file: str, name: str, expression: str) -> dict:
        """expression uses column names, e.g. 'Prix * Quantite'."""
        p = _path(workdir, file)
        snap = _snapshot(p)
        wb = load_workbook(p)
        ws = wb.active
        cols = {h.lower(): get_column_letter(i + 1) for i, h in enumerate(_header(ws))}
        new = ws.max_column + 1
        ws.cell(row=1, column=new, value=name)
        for r in range(2, ws.max_row + 1):
            expr = expression
            for h in sorted(cols, key=len, reverse=True):
                expr = _replace_word(expr, h, f"{cols[h]}{r}")
            ws.cell(row=r, column=new, value="=" + expr)
        wb.save(p)
        return {"column": name, "letter": get_column_letter(new), "snapshot": snap}

    def aggregate(file: str, column: str, op: str = "sum", where_column: str | None = None, where_value: str | None = None) -> dict:
        ws = load_workbook(_path(workdir, file), data_only=True).active
        ci = _col_index(ws, column)
        column = _header(ws)[ci - 1]
        rows = list(ws.iter_rows(min_row=2, values_only=True))
        if where_column:
            wi = _col_index(ws, where_column)
            rows = [r for r in rows if str(r[wi - 1]).lower() == str(where_value).lower()]
        vals = [r[ci - 1] for r in rows if isinstance(r[ci - 1], (int, float))]
        if not vals:
            raise ValueError(f"no numeric values in '{column}'")
        res = {"sum": sum(vals), "mean": sum(vals) / len(vals), "min": min(vals), "max": max(vals),
               "count": len(vals)}[op]
        out = {"column": column, "op": op, "value": res}
        if where_column:
            out["where"] = f"{_header(ws)[wi - 1]} = {where_value}"
        return out

    def filter_rows(file: str, column: str, value: str) -> dict:
        ws = load_workbook(_path(workdir, file), data_only=True).active
        ci = _col_index(ws, column)
        rows = [list(r) for r in ws.iter_rows(min_row=2, values_only=True) if str(r[ci - 1]).lower() == str(value).lower()]
        return {"columns": _header(ws), "rows": rows, "count": len(rows)}

    def sort_rows(file: str, column: str, descending: bool = False) -> dict:
        p = _path(workdir, file)
        snap = _snapshot(p)
        wb = load_workbook(p)
        ws = wb.active
        ci = _col_index(ws, column)
        column = _header(ws)[ci - 1]
        rows = [list(r) for r in ws.iter_rows(min_row=2, values_only=True)]
        rows.sort(key=lambda r: (r[ci - 1] is None, r[ci - 1]), reverse=bool(descending))
        for i, r in enumerate(rows, start=2):
            for j, v in enumerate(r, start=1):
                ws.cell(row=i, column=j, value=v)
        wb.save(p)
        return {"sorted_by": column, "descending": bool(descending), "snapshot": snap}

    def restore_snapshot(file: str, snapshot: str) -> dict:
        shutil.copy(snapshot, _path(workdir, file))
        return {"restored": file, "from": snapshot}

    F = "excel"
    file_p = Param("file", "str", "nom du classeur .xlsx")
    return [
        ToolSpec("excel_create_workbook", "Créer un nouveau classeur Excel avec des colonnes", [file_p, Param("columns", "list", "noms des colonnes")],
                 create_workbook, F, side_effect=True, compensate="excel_delete_workbook", tags=["nouveau", "fichier", "tableur"], related=["excel_append_row"]),
        ToolSpec("excel_delete_workbook", "Supprimer ou restaurer un classeur Excel", [file_p, Param("snapshot", "str", "copie de sauvegarde", required=False)],
                 delete_workbook, F, side_effect=True, tags=["supprimer", "fichier"]),
        ToolSpec("excel_list_sheets", "Lister les feuilles d'un classeur Excel", [file_p], list_sheets, F, tags=["onglets", "feuilles"], related=["excel_read_rows"]),
        ToolSpec("excel_read_rows", "Lire et afficher les lignes d'un classeur Excel", [file_p, Param("limit", "int", "nombre de lignes", required=False)],
                 read_rows, F, tags=["afficher", "voir", "contenu", "lignes", "tableau"], related=["excel_filter_rows", "excel_aggregate"]),
        ToolSpec("excel_append_row", "Ajouter une ligne de valeurs à la fin d'un classeur Excel", [file_p, Param("values", "list", "valeurs de la ligne")],
                 append_row, F, side_effect=True, compensate="excel_restore_snapshot", tags=["insérer", "nouvelle ligne", "saisir"], related=["excel_read_rows"]),
        ToolSpec("excel_add_formula_column", "Ajouter une colonne calculée par une formule entre colonnes", [file_p, Param("name", "str", "nom de la nouvelle colonne"), Param("expression", "str", "formule, ex. Prix * Quantite")],
                 add_formula_column, F, side_effect=True, compensate="excel_restore_snapshot", tags=["calcul", "formule", "total", "colonne"], related=["excel_aggregate"]),
        ToolSpec("excel_aggregate", "Calculer la somme, la moyenne, le min, le max ou le nombre d'une colonne Excel", [file_p, Param("column", "str", "colonne"), Param("op", "str", "opération", required=False, choices=["sum", "mean", "min", "max", "count"]),
                  Param("where_column", "str", "colonne de filtre", required=False), Param("where_value", "str", "valeur du filtre", required=False)],
                 aggregate, F, tags=["somme", "total", "moyenne", "statistiques", "maximum", "minimum"], related=["excel_filter_rows"]),
        ToolSpec("excel_filter_rows", "Filtrer les lignes d'un classeur Excel selon la valeur d'une colonne", [file_p, Param("column", "str", "colonne"), Param("value", "str", "valeur recherchée")],
                 filter_rows, F, tags=["filtrer", "chercher", "où", "lignes"], related=["excel_aggregate", "excel_read_rows"]),
        ToolSpec("excel_sort_rows", "Trier les lignes d'un classeur Excel selon une colonne", [file_p, Param("column", "str", "colonne"), Param("descending", "bool", "ordre décroissant", required=False)],
                 sort_rows, F, side_effect=True, compensate="excel_restore_snapshot", tags=["trier", "classer", "ordre"], related=["excel_read_rows"]),
        ToolSpec("excel_restore_snapshot", "Restaurer un classeur Excel depuis une sauvegarde", [file_p, Param("snapshot", "str", "chemin de la sauvegarde")],
                 restore_snapshot, F, side_effect=True, tags=["annuler", "restaurer"]),
    ]


def _replace_word(text: str, word: str, repl: str) -> str:
    import re
    return re.sub(rf"(?i)(?<![\w]){re.escape(word)}(?![\w])", repl, text)
