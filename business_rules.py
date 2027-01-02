"""Rules shared by the agent's input gate and the read-only MCP server."""
MAX_DISCOUNT_PERCENT = 80
READ_ONLY_TOOLS = frozenset({"get_product_stock", "get_product_price", "calculate_product_discount",
                             "summarize_sales", "list_products", "get_sale_transaction"})
