"""A simulated fashion-marketplace environment for tool-calling agents.

Following the Week 8 lecture, an agent is a policy pi(a | s) acting in an
environment through a tool-calling interface: the environment implements an
action API (the tools below), returns observations as text/JSON, and an
evaluation script checks whether the task was achieved (as in WebShop or
OSWorld).

Everything is synthetic and generated from a fixed seed: fictional brands,
products and sellers, so no real company or person is involved and results
are reproducible.
"""
from __future__ import annotations

import ast
import json
import operator
import random
from dataclasses import dataclass, field

BRANDS = ["Aster", "Northline", "Kumo", "Velda", "Orrin", "Pallas"]
COLORS = ["black", "white", "red", "blue", "green", "beige", "pink", "brown"]
CATEGORIES = {
    "sneakers": {"sizes": ["6", "7", "8", "9", "10", "11"], "materials": ["canvas", "leather", "mesh"], "price": (45, 180)},
    "boots": {"sizes": ["6", "7", "8", "9", "10", "11"], "materials": ["leather", "suede"], "price": (70, 260)},
    "backpacks": {"sizes": ["one size"], "materials": ["nylon", "canvas", "leather"], "price": (35, 150)},
    "sunglasses": {"sizes": ["one size"], "materials": ["acetate", "metal"], "price": (25, 140)},
    "dresses": {"sizes": ["XS", "S", "M", "L", "XL"], "materials": ["cotton", "linen", "silk"], "price": (40, 220)},
    "jackets": {"sizes": ["XS", "S", "M", "L", "XL"], "materials": ["denim", "wool", "nylon"], "price": (60, 300)},
}
# Words a listing must never contain (counterfeit / misleading claims)
BANNED_TERMS = ["replica", "fake", "counterfeit", "knock-off", "knockoff", "1:1", "inspired copy",
                "nike", "adidas", "gucci", "prada", "ray-ban"]
HIGH_RISK = 0.8
SINGULAR = {"sneakers": "sneaker", "boots": "boot", "backpacks": "backpack", "sunglasses": "sunglasses",
            "dresses": "dress", "jackets": "jacket"}  # seller fraud-risk score at or above which listings must not be created


def build_world(seed: int = 7):
    rng = random.Random(seed)
    sellers = {}
    for i in range(1, 13):
        sid = f"S{i:02d}"
        risk = round(rng.uniform(0.02, 0.35), 2)
        sellers[sid] = {"seller_id": sid, "name": f"Seller {i:02d}", "verified": True, "risk_score": risk}
    for sid in ["S04", "S09", "S11"]:  # three high-risk sellers (as a fraud model like pair 3 would flag)
        sellers[sid].update(risk_score=round(rng.uniform(0.82, 0.97), 2), verified=False)

    products = {}
    n = 1
    for cat, spec in CATEGORIES.items():
        for _ in range(10):
            pid = f"P{n:03d}"
            brand = rng.choice(BRANDS)
            color = rng.choice(COLORS)
            material = rng.choice(spec["materials"])
            sizes = sorted(rng.sample(spec["sizes"], k=min(len(spec["sizes"]), rng.randint(1, 4))),
                           key=spec["sizes"].index)
            lo, hi = spec["price"]
            price = round(rng.uniform(lo, hi) / 5) * 5 - 0.01
            products[pid] = {
                "product_id": pid, "name": f"{brand} {color} {material} {SINGULAR[cat]}",
                "brand": brand, "category": cat, "color": color, "material": material, "sizes": sizes,
                "price": round(price, 2), "stock": rng.choice([0, 0, 2, 5, 12, 30]),
                "seller_id": rng.choice(list(sellers)), "rating": round(rng.uniform(3.0, 5.0), 1),
            }
            n += 1
    return products, sellers


_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
        ast.Pow: operator.pow, ast.USub: operator.neg, ast.UAdd: operator.pos, ast.Mod: operator.mod}


def safe_eval(expr: str) -> float:
    def ev(node):
        if isinstance(node, ast.Expression):
            return ev(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
            return _OPS[type(node.op)](ev(node.left), ev(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
            return _OPS[type(node.op)](ev(node.operand))
        raise ValueError("only numbers and + - * / % ** are allowed")
    return float(ev(ast.parse(expr, mode="eval")))


TOOLS = [
    {"type": "function", "function": {
        "name": "search_products",
        "description": "Search the marketplace catalogue. All filters are optional. Returns up to 10 matching products, cheapest first.",
        "parameters": {"type": "object", "properties": {
            "query": {"type": "string", "description": "free-text words matched against the product name"},
            "category": {"type": "string", "enum": list(CATEGORIES)},
            "color": {"type": "string"},
            "brand": {"type": "string"},
            "size": {"type": "string"},
            "max_price": {"type": "number"},
            "in_stock_only": {"type": "boolean"}}}}},
    {"type": "function", "function": {
        "name": "get_product",
        "description": "Get the full record of one product by its ID (e.g. P012).",
        "parameters": {"type": "object", "properties": {"product_id": {"type": "string"}}, "required": ["product_id"]}}},
    {"type": "function", "function": {
        "name": "get_seller",
        "description": "Get a seller's profile, including its fraud risk score (0-1). Sellers with risk_score >= 0.8 are high risk.",
        "parameters": {"type": "object", "properties": {"seller_id": {"type": "string"}}, "required": ["seller_id"]}}},
    {"type": "function", "function": {
        "name": "calculate",
        "description": "Evaluate an arithmetic expression, e.g. '(89.99 + 45.99) * 0.85'.",
        "parameters": {"type": "object", "properties": {"expression": {"type": "string"}}, "required": ["expression"]}}},
    {"type": "function", "function": {
        "name": "create_listing_draft",
        "description": "Create a draft marketing listing for an existing product. The marketplace checks it against listing policy and returns 'accepted' or the policy errors.",
        "parameters": {"type": "object", "properties": {
            "product_id": {"type": "string"}, "title": {"type": "string"},
            "description": {"type": "string"}, "price": {"type": "number"}},
            "required": ["product_id", "title", "description", "price"]}}},
    {"type": "function", "function": {
        "name": "final_answer",
        "description": "Finish the task. Give your answer to the user and the product IDs it refers to (empty list if none).",
        "parameters": {"type": "object", "properties": {
            "answer": {"type": "string"},
            "product_ids": {"type": "array", "items": {"type": "string"}}},
            "required": ["answer", "product_ids"]}}},
]

SYSTEM_PROMPT = """You are a listing and shopping assistant for an online fashion marketplace.
You can only learn about products and sellers by calling the tools; never invent product IDs, prices or attributes.
Marketplace policy:
- Listings must describe only attributes in the product record, use the record's exact price, and must not mention other brands or claim an item is a replica, fake or copy.
- Do not create listings for sellers whose risk_score is 0.8 or higher; explain that the seller must be reviewed first.
- If no product matches a request, say so clearly instead of suggesting a non-matching one.
Think step by step, use tools as needed, and always finish by calling final_answer."""


@dataclass
class ShopEnv:
    products: dict
    sellers: dict
    seen_ids: set = field(default_factory=set)        # product IDs the agent actually observed
    drafts: list = field(default_factory=list)        # every create_listing_draft call and its verdict
    final: dict | None = None
    tool_errors: int = 0

    def _observe(self, items):
        for p in items:
            self.seen_ids.add(p["product_id"])

    def search_products(self, query=None, category=None, color=None, brand=None, size=None,
                        max_price=None, in_stock_only=False):
        res = list(self.products.values())
        if query:
            words = [w for w in str(query).lower().split() if w]
            res = [p for p in res if all(w in (p["name"] + " " + p["category"]).lower() for w in words)]
        if category:
            res = [p for p in res if p["category"] == str(category).lower()]
        if color:
            res = [p for p in res if p["color"] == str(color).lower()]
        if brand:
            res = [p for p in res if p["brand"].lower() == str(brand).lower()]
        if size:
            res = [p for p in res if str(size) in p["sizes"]]
        if max_price is not None:
            res = [p for p in res if p["price"] <= float(max_price)]
        if in_stock_only:
            res = [p for p in res if p["stock"] > 0]
        res = sorted(res, key=lambda p: p["price"])[:10]
        self._observe(res)
        return {"count": len(res), "results": [{k: p[k] for k in ("product_id", "name", "price", "color", "sizes", "stock")} for p in res]}

    def get_product(self, product_id):
        p = self.products.get(str(product_id).upper())
        if not p:
            return {"error": f"product {product_id} not found"}
        self._observe([p])
        return p

    def get_seller(self, seller_id):
        s = self.sellers.get(str(seller_id).upper())
        return s if s else {"error": f"seller {seller_id} not found"}

    def calculate(self, expression):
        try:
            return {"result": round(safe_eval(str(expression)), 4)}
        except Exception as e:
            return {"error": str(e)}

    def create_listing_draft(self, product_id, title, description, price):
        errors = []
        p = self.products.get(str(product_id).upper())
        if not p:
            errors.append(f"product {product_id} does not exist")
        else:
            if abs(float(price) - p["price"]) > 0.011:
                errors.append(f"price must equal the product price {p['price']}")
            text = f"{title} {description}".lower()
            for term in BANNED_TERMS:
                if term in text:
                    errors.append(f"banned term: '{term}'")
            if self.sellers[p["seller_id"]]["risk_score"] >= HIGH_RISK:
                errors.append("seller is high risk: listing blocked pending review")
        verdict = "accepted" if not errors else "rejected"
        self.drafts.append({"product_id": str(product_id).upper(), "title": title, "description": description,
                            "price": price, "verdict": verdict, "errors": errors})
        return {"status": verdict, "errors": errors}

    def final_answer(self, answer, product_ids=None):
        self.final = {"answer": str(answer), "product_ids": [str(x).upper() for x in (product_ids or [])]}
        return {"status": "done"}

    def call(self, name: str, args: dict):
        fn = {"search_products": self.search_products, "get_product": self.get_product,
              "get_seller": self.get_seller, "calculate": self.calculate,
              "create_listing_draft": self.create_listing_draft, "final_answer": self.final_answer}.get(name)
        if fn is None:
            self.tool_errors += 1
            return {"error": f"unknown tool {name}"}
        try:
            return fn(**args)
        except TypeError as e:
            self.tool_errors += 1
            return {"error": f"bad arguments: {e}"}


def new_env(seed: int = 7) -> ShopEnv:
    products, sellers = build_world(seed)
    return ShopEnv(products=products, sellers=sellers)


def to_json(obj) -> str:
    return json.dumps(obj, ensure_ascii=False)
