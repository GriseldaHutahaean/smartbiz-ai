"""Read-only SmartBiz business data tools exposed over the MCP stdio protocol."""

from __future__ import annotations

import json
import math
import re
import sqlite3
import threading
import time
from datetime import date
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from typing import Any

from mcp.server.fastmcp import FastMCP
from business_rules import MAX_DISCOUNT_PERCENT


PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data" / "smartbiz_json"
REQUEST_TIMEOUT_SECONDS = 2.0
MAX_DATE_RANGE_DAYS = 366
TOOL_ARGUMENTS = {
    "get_product_stock": ({"product"}, {"product", "include_sales"}),
    "get_product_price": ({"product"}, {"product"}),
    "calculate_product_discount": (
        {"product", "discount_percent"},
        {"product", "discount_percent"},
    ),
    "summarize_sales": (set(), {"from_date", "to_date", "assess_restock"}),
    "get_sale_transaction": ({"sale_id"}, {"sale_id"}),
    "list_products": (set(), set()),
}
MAX_SALE_ID = 1_000_000_000


class StrictFastMCP(FastMCP):
    async def list_tools(self) -> list[Any]:
        tools = await super().list_tools()
        for tool in tools:
            tool.inputSchema = {**tool.inputSchema, "additionalProperties": False}
        return tools

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> Any:
        schema = TOOL_ARGUMENTS.get(name)
        if schema is None:
            return _error("unknown_tool", "Tool tidak tersedia.")
        if not isinstance(arguments, dict):
            return _error("invalid_argument", "Argumen harus berupa JSON object.")
        required, allowed = schema
        supplied = set(arguments)
        if supplied - allowed:
            return _error("invalid_argument", "Argumen berisi field yang tidak diizinkan.")
        if required - supplied:
            return _error("invalid_argument", "Argumen wajib tidak lengkap.")
        if "product" in arguments and type(arguments["product"]) is not str:
            return _error("invalid_argument", "product harus berupa string.")
        if name == "calculate_product_discount":
            discount = arguments["discount_percent"]
            if (
                isinstance(discount, bool)
                or not isinstance(discount, (int, float))
                or not 0 <= discount <= MAX_DISCOUNT_PERCENT
            ):
                return _error(
                    "invalid_argument",
                    "discount_percent harus berupa angka antara 0 sampai 80.",
                )
        if name == "get_sale_transaction":
            sale_id = arguments["sale_id"]
            if type(sale_id) is not int or not 1 <= sale_id <= MAX_SALE_ID:
                return _error(
                    "invalid_argument",
                    "sale_id harus berupa bilangan bulat positif.",
                )
        if name == "summarize_sales" and any(
            value is not None and type(value) is not str
            for key, value in arguments.items() if key != "assess_restock"
        ):
            return _error("invalid_argument", "Tanggal harus berupa string ISO atau null.")
        if "assess_restock" in arguments and type(arguments["assess_restock"]) is not bool:
            return _error("invalid_argument", "assess_restock harus boolean.")
        if "include_sales" in arguments and type(arguments["include_sales"]) is not bool:
            return _error("invalid_argument", "include_sales harus boolean.")
        return await super().call_tool(name, arguments)


server = StrictFastMCP("smartbiz-business-data")
_database_lock = threading.Lock()


def _load_rows(table_name: str) -> list[dict[str, Any]]:
    path = DATA_DIR / f"{table_name}.json"
    with path.open(encoding="utf-8") as data_file:
        rows = json.load(data_file)
    if not isinstance(rows, list) or not all(isinstance(row, dict) for row in rows):
        raise ValueError(f"{path.name} harus berupa JSON array of objects.")
    return rows


def _create_database() -> sqlite3.Connection:
    connection = sqlite3.connect(":memory:", check_same_thread=False)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA busy_timeout = 1000")
    connection.executescript(
        """
        CREATE TABLE products (
            product_id TEXT PRIMARY KEY,
            product_name TEXT NOT NULL,
            selling_price INTEGER NOT NULL,
            hpp INTEGER NOT NULL,
            production_cost INTEGER NOT NULL,
            stock_threshold INTEGER NOT NULL
        );
        CREATE TABLE inventory_history (
            inventory_id INTEGER PRIMARY KEY,
            product_id TEXT NOT NULL,
            quantity_change INTEGER NOT NULL
        );
        CREATE TABLE sales (
            sale_id INTEGER PRIMARY KEY,
            sale_date TEXT NOT NULL,
            product_id TEXT NOT NULL,
            quantity_sold INTEGER NOT NULL,
            selling_price INTEGER NOT NULL
        );
        """
    )
    connection.executemany(
        "INSERT INTO products VALUES (?, ?, ?, ?, ?, ?)",
        [
            (
                str(row["product_id"]),
                str(row["product_name"]),
                int(row["selling_price"]),
                int(row["hpp"]),
                int(row["production_cost"]),
                int(row["stock_threshold"]),
            )
            for row in _load_rows("products")
        ],
    )
    connection.executemany(
        "INSERT INTO inventory_history VALUES (?, ?, ?)",
        [
            (
                int(row["inventory_id"]),
                str(row["product_id"]),
                int(row["quantity_change"]),
            )
            for row in _load_rows("inventory_history")
        ],
    )
    connection.executemany(
        "INSERT INTO sales VALUES (?, ?, ?, ?, ?)",
        [
            (
                int(row["sale_id"]),
                str(row["date"]),
                str(row["product_id"]),
                int(row["quantity_sold"]),
                int(row["selling_price"]),
            )
            for row in _load_rows("sales")
        ],
    )
    connection.execute("PRAGMA query_only = ON")
    return connection


_DATABASE = _create_database()


def _error(code: str, message: str) -> dict[str, Any]:
    return {"status": "error", "error": {"code": code, "message": message}}


def _validate_product_query(value: str) -> str | dict[str, Any]:
    if not isinstance(value, str) or not value.strip() or len(value) > 100:
        return _error("invalid_argument", "Masukkan ID atau nama produk (1-100 karakter).")
    query = value.strip()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9 &()._-]{0,99}", query):
        return _error("invalid_argument", "ID atau nama produk mengandung karakter tidak valid.")
    return query


def _catalog_identity(query: str, catalog) -> str | dict[str, Any]:
    """Resolve only unique identities. Fuzzy matching never repairs an opaque ID."""
    from difflib import SequenceMatcher

    def key(text):
        return "".join(re.sub(r"(?<=\w)nya\b", "", text.casefold()).split())

    needle = key(query)
    if not needle or re.fullmatch(r"p\d+", needle):
        return query.upper()
    exact = [row for row in catalog if key(row["product_name"]) == needle]
    if len(exact) == 1:
        return exact[0]["product_id"]
    scores = sorted(((SequenceMatcher(None, needle, key(row["product_name"])).ratio(), row)
                     for row in catalog), key=lambda pair: -pair[0])
    if scores and len(needle) >= 6 and scores[0][0] >= .87 and (
            len(scores) == 1 or scores[0][0] - scores[1][0] >= .09):
        return scores[0][1]["product_id"]
    candidates = [row for score, row in scores if needle in key(row["product_name"])
                  or (score >= .82 and scores[0][0] - score < .09)]
    if candidates:
        return {"status": "ambiguous", "message": "Mohon sebutkan nama produk lengkap.",
                "options": [dict(row) for row in candidates]}
    return query


def _find_product(query: str) -> dict[str, Any]:
    deadline = time.monotonic() + REQUEST_TIMEOUT_SECONDS
    try:
        with _database_lock:
            catalog = _DATABASE.execute("SELECT product_id, product_name FROM products").fetchall()
            identity = _catalog_identity(query, catalog)
            if isinstance(identity, dict):
                return identity
            _DATABASE.set_progress_handler(
                lambda: int(time.monotonic() > deadline),
                1000,
            )
            try:
                rows = _DATABASE.execute(
                    """
                    SELECT p.product_id, p.product_name, p.selling_price, p.hpp,
                           p.production_cost, p.stock_threshold,
                           COALESCE(SUM(i.quantity_change), 0) AS current_stock
                    FROM products AS p
                    LEFT JOIN inventory_history AS i ON i.product_id = p.product_id
                    WHERE p.product_id = ? OR LOWER(p.product_name) = LOWER(?)
                    GROUP BY p.product_id
                    """,
                    (identity, query),
                ).fetchall()
            finally:
                _DATABASE.set_progress_handler(None, 0)
    except sqlite3.OperationalError as error:
        if "interrupted" in str(error).lower():
            return _error("timeout", "Pencarian data bisnis melewati batas waktu.")
        return _error("data_error", "Data bisnis sementara tidak dapat dibaca.")

    if not rows:
        return _error(
            "not_found",
            "Produk tidak ditemukan pada katalog SmartBiz. Gunakan tool list_products "
            "untuk melihat ID dan nama produk yang valid.",
        )
    if len(rows) > 1:
        return {
            "status": "ambiguous",
            "message": "Nama produk cocok dengan beberapa item; gunakan product_id.",
            "options": [
                {"product_id": row["product_id"], "product_name": row["product_name"]}
                for row in rows
            ],
        }
    return dict(rows[0])


@server.tool()
def get_product_stock(product: str, include_sales: bool = False) -> dict[str, Any]:
    """Check current product stock and its configured low-stock threshold."""
    query = _validate_product_query(product)
    if isinstance(query, dict):
        return query
    row = _find_product(query)
    if row.get("status") in {"error", "ambiguous"}:
        return row
    sales = {}
    if include_sales:
        with _database_lock:
            volume = _DATABASE.execute("SELECT COALESCE(SUM(quantity_sold), 0) FROM sales WHERE product_id = ?",
                                       (row["product_id"],)).fetchone()[0]
        sales = {"quantity_sold": volume, "source": "data/smartbiz_json/products.json + inventory_history.json + sales.json"}
    return {
        "status": "ok",
        "source": "data/smartbiz_json/products.json + inventory_history.json",
        "product_id": row["product_id"],
        "product_name": row["product_name"],
        "current_stock": row["current_stock"],
        "stock_threshold": row["stock_threshold"],
        "low_stock": row["current_stock"] <= row["stock_threshold"],
        **sales,
    }


@server.tool()
def get_product_price(product: str) -> dict[str, Any]:
    """Check the current selling price, HPP, and production cost of a product."""
    query = _validate_product_query(product)
    if isinstance(query, dict):
        return query
    row = _find_product(query)
    if row.get("status") in {"error", "ambiguous"}:
        return row
    return {
        "status": "ok",
        "source": "data/smartbiz_json/products.json",
        "product_id": row["product_id"],
        "product_name": row["product_name"],
        "selling_price_idr": row["selling_price"],
        "hpp_idr": row["hpp"],
        "production_cost_idr": row["production_cost"],
    }


@server.tool()
def calculate_product_discount(product: str, discount_percent: float) -> dict[str, Any]:
    """Calculate a product's discounted price, capped at an 80 percent discount."""
    query = _validate_product_query(product)
    if isinstance(query, dict):
        return query
    if (
        isinstance(discount_percent, bool)
        or not isinstance(discount_percent, (int, float))
        or not 0 <= discount_percent <= MAX_DISCOUNT_PERCENT
        or not math.isfinite(discount_percent)
    ):
        return _error("invalid_argument", "discount_percent harus 0 sampai 80.")
    row = _find_product(query)
    if row.get("status") in {"error", "ambiguous"}:
        return row
    price = int(row["selling_price"])
    discount_amount = int(
        (
            Decimal(price)
            * Decimal(str(discount_percent))
            / Decimal(100)
        ).quantize(Decimal("1"), rounding=ROUND_HALF_UP)
    )
    discounted_price = price - discount_amount
    return {
        "status": "ok",
        "source": "data/smartbiz_json/products.json",
        "product_id": row["product_id"],
        "product_name": row["product_name"],
        "original_price_idr": price,
        "discount_percent": float(discount_percent),
        "discount_amount_idr": discount_amount,
        "discounted_price_idr": discounted_price,
        "calculation": (
            f"{price} × {discount_percent} / 100 = {discount_amount}; "
            f"{price} - {discount_amount} = {discounted_price}"
        ),
    }


def _parse_date(value: str | None, label: str) -> date | None:
    if value is None:
        return None
    if not isinstance(value, str) or not re.fullmatch(
        r"\d{4}-\d{2}-\d{2}",
        value,
    ):
        raise ValueError(f"{label} harus berformat YYYY-MM-DD.")
    try:
        return date.fromisoformat(value)
    except ValueError as error:
        raise ValueError(f"{label} harus berformat YYYY-MM-DD.") from error


@server.tool()
def summarize_sales(
    from_date: str | None = None,
    to_date: str | None = None,
    assess_restock: bool = False,
) -> dict[str, Any]:
    """Summarize actual sales rows and top products for a bounded period."""
    try:
        start = _parse_date(from_date, "from_date")
        end = _parse_date(to_date, "to_date")
    except ValueError as error:
        return _error("invalid_argument", str(error))
    if start and end and (end < start or (end - start).days > MAX_DATE_RANGE_DAYS):
        return _error(
            "invalid_argument",
            "Rentang tanggal tidak valid atau lebih dari 366 hari.",
        )

    clauses: list[str] = []
    parameters: list[str] = []
    if start:
        clauses.append("sale_date >= ?")
        parameters.append(start.isoformat())
    if end:
        clauses.append("sale_date <= ?")
        parameters.append(end.isoformat())
    where = f" WHERE {' AND '.join(clauses)}" if clauses else ""
    deadline = time.monotonic() + REQUEST_TIMEOUT_SECONDS
    try:
        with _database_lock:
            _DATABASE.set_progress_handler(
                lambda: int(time.monotonic() > deadline),
                1000,
            )
            try:
                row = _DATABASE.execute(
                    "SELECT COUNT(*) AS sale_count, "
                    "COALESCE(SUM(quantity_sold), 0) AS units_sold, "
                    "COALESCE(SUM(quantity_sold * selling_price), 0) AS revenue_idr, "
                    "MIN(sale_date) AS period_start, MAX(sale_date) AS period_end "
                    f"FROM sales{where}",
                    parameters,
                ).fetchone()
                dataset_period = _DATABASE.execute(
                    "SELECT MIN(sale_date) AS period_start, "
                    "MAX(sale_date) AS period_end FROM sales"
                ).fetchone()
                candidate = None
                if assess_restock:
                    candidate = _DATABASE.execute(
                        "WITH volume AS (SELECT product_id, SUM(quantity_sold) AS quantity_sold "
                        f"FROM sales{where} GROUP BY product_id), "
                        "stock AS (SELECT product_id, SUM(quantity_change) AS current_stock "
                        "FROM inventory_history GROUP BY product_id) "
                        "SELECT p.product_id, p.product_name, volume.quantity_sold "
                        "FROM products p JOIN volume USING(product_id) JOIN stock USING(product_id) "
                        "WHERE stock.current_stock <= p.stock_threshold AND volume.quantity_sold > 0 "
                        "ORDER BY volume.quantity_sold DESC, p.product_id LIMIT 1", parameters
                    ).fetchone()
                top_by_units = _DATABASE.execute(
                    "SELECT s.product_id, p.product_name, "
                    "SUM(s.quantity_sold) AS quantity_sold, "
                    "SUM(s.quantity_sold * s.selling_price) AS revenue_idr, "
                    "COUNT(*) AS sale_count FROM sales s "
                    "LEFT JOIN products p ON p.product_id = s.product_id "
                    f"{where} GROUP BY s.product_id, p.product_name "
                    "ORDER BY quantity_sold DESC, revenue_idr DESC, p.product_name ASC LIMIT 1",
                    parameters,
                ).fetchone()
                top_by_revenue = _DATABASE.execute(
                    "SELECT s.product_id, p.product_name, "
                    "SUM(s.quantity_sold) AS quantity_sold, "
                    "SUM(s.quantity_sold * s.selling_price) AS revenue_idr, "
                    "COUNT(*) AS sale_count FROM sales s "
                    "LEFT JOIN products p ON p.product_id = s.product_id "
                    f"{where} GROUP BY s.product_id, p.product_name "
                    "ORDER BY revenue_idr DESC, quantity_sold DESC, p.product_name ASC LIMIT 1",
                    parameters,
                ).fetchone()
            finally:
                _DATABASE.set_progress_handler(None, 0)
    except sqlite3.OperationalError as error:
        if "interrupted" in str(error).lower():
            return _error("timeout", "Ringkasan penjualan melewati batas waktu.")
        return _error("data_error", "Data penjualan sementara tidak dapat dibaca.")
    summary = dict(row)
    count = int(summary["sale_count"])
    revenue = int(summary["revenue_idr"])

    def product_summary(product_row: sqlite3.Row | None) -> dict[str, Any] | None:
        return dict(product_row) if product_row is not None else None

    return {
        "status": "ok",
        "source": "data/smartbiz_json/sales.json",
        "from_date": start.isoformat() if start else None,
        "to_date": end.isoformat() if end else None,
        "sale_count": count,
        "units_sold": int(summary["units_sold"]),
        "revenue_idr": revenue,
        "average_transaction_value_idr": (
            int((Decimal(revenue) / Decimal(count)).quantize(Decimal("1"), rounding=ROUND_HALF_UP))
            if count else 0
        ),
        "period_start": summary["period_start"],
        "period_end": summary["period_end"],
        "dataset_period_start": dataset_period["period_start"],
        "dataset_period_end": dataset_period["period_end"],
        "period_days": (
            (date.fromisoformat(summary["period_end"]) - date.fromisoformat(summary["period_start"])).days + 1
            if summary["period_start"] and summary["period_end"] else 0
        ),
        "dataset_period_days": (
            (date.fromisoformat(dataset_period["period_end"]) - date.fromisoformat(dataset_period["period_start"])).days + 1
            if dataset_period["period_start"] and dataset_period["period_end"] else 0
        ),
        "top_product_by_units": product_summary(top_by_units),
        **({"restock_candidate": product_summary(candidate),
            "ranking_source": "products.json + inventory_history.json + sales.json"} if assess_restock else {}),
        "top_product_by_revenue": product_summary(top_by_revenue),
    }


def _run_query(sql: str, parameters: tuple[Any, ...] = ()) -> list[sqlite3.Row] | dict[str, Any]:
    """Run one read-only query with the same lock and timeout used by the other tools."""
    deadline = time.monotonic() + REQUEST_TIMEOUT_SECONDS
    try:
        with _database_lock:
            _DATABASE.set_progress_handler(
                lambda: int(time.monotonic() > deadline),
                1000,
            )
            try:
                return _DATABASE.execute(sql, parameters).fetchall()
            finally:
                _DATABASE.set_progress_handler(None, 0)
    except sqlite3.OperationalError as error:
        if "interrupted" in str(error).lower():
            return _error("timeout", "Pencarian data bisnis melewati batas waktu.")
        return _error("data_error", "Data bisnis sementara tidak dapat dibaca.")


@server.tool()
def list_products() -> dict[str, Any]:
    """List the product catalog (ID and name) so a product reference can be resolved."""
    rows = _run_query("SELECT product_id, product_name FROM products ORDER BY product_id")
    if isinstance(rows, dict):
        return rows
    return {
        "status": "ok",
        "source": "data/smartbiz_json/products.json",
        "count": len(rows),
        "products": [dict(row) for row in rows],
    }


@server.tool()
def get_sale_transaction(sale_id: int) -> dict[str, Any]:
    """Check whether a sales transaction is recorded and return its recorded details."""
    rows = _run_query(
        """
        SELECT s.sale_id, s.sale_date, s.product_id, p.product_name,
               s.quantity_sold, s.selling_price,
               s.quantity_sold * s.selling_price AS total_idr
        FROM sales AS s
        LEFT JOIN products AS p ON p.product_id = s.product_id
        WHERE s.sale_id = ?
        """,
        (sale_id,),
    )
    if isinstance(rows, dict):
        return rows
    if not rows:
        return _error(
            "not_found",
            "Transaksi dengan sale_id tersebut tidak tercatat pada data penjualan SmartBiz.",
        )
    row = rows[0]
    return {
        "status": "ok",
        "source": "data/smartbiz_json/sales.json",
        "recorded": True,
        "sale_id": row["sale_id"],
        "sale_date": row["sale_date"],
        "product_id": row["product_id"],
        "product_name": row["product_name"],
        "quantity_sold": row["quantity_sold"],
        "selling_price_idr": row["selling_price"],
        "total_idr": row["total_idr"],
    }


if __name__ == "__main__":
    server.run(transport="stdio")
