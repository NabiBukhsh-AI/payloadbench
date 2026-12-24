"""Synthetic, seeded sample traces. The values are invented and describe nobody."""

from __future__ import annotations

import random
from collections.abc import Callable, Iterator

from payloadbench.models import ToolCall
from payloadbench.payload import Json, dumps

_CITIES = ["Lisbon", "Nairobi", "Oslo", "Lima", "Kyoto", "Quito"]
_PEOPLE = ["Ada", "Bram", "Chidi", "Dana", "Emre", "Farah", "Goran", "Hana"]
_ADJECTIVES = ["Compact", "Folding", "Heavy-duty", "Solar", "Wireless", "Quiet"]
_NOUNS = ["Lamp", "Desk", "Kettle", "Drill", "Speaker", "Backpack"]


def _products(rng: random.Random) -> Json:
    """A flat list: every record has the same scalar fields."""
    return [
        {
            "id": product_id,
            "name": f"{rng.choice(_ADJECTIVES)} {rng.choice(_NOUNS)}",
            "category": rng.choice(["home", "office", "outdoor"]),
            "price": round(rng.uniform(5, 400), 2),
            "in_stock": rng.random() < 0.7,
        }
        for product_id in rng.sample(range(1000, 9999), rng.randint(15, 30))
    ]


def _orders(rng: random.Random) -> Json:
    """A nested list: records hold objects and lists of varying length."""
    return {
        "total": rng.randint(50, 500),
        "orders": [
            {
                "id": f"ord_{order_id}",
                "status": rng.choice(["paid", "shipped", "refunded"]),
                "customer": {"name": rng.choice(_PEOPLE), "city": rng.choice(_CITIES)},
                "lines": [
                    {"sku": f"SKU-{rng.randint(100, 999)}", "quantity": rng.randint(1, 5)}
                    for _ in range(rng.randint(1, 3))
                ],
                "tags": rng.sample(["gift", "express", "fragile"], rng.randint(0, 2)),
            }
            for order_id in rng.sample(range(10000, 99999), rng.randint(5, 12))
        ],
    }


def _events(rng: random.Random) -> Json:
    """Records whose fields vary with their type."""
    events = []
    for event_id in rng.sample(range(100000, 999999), rng.randint(8, 20)):
        event: dict[str, Json] = {
            "id": event_id,
            "type": rng.choice(["login", "purchase", "error"]),
            "user": rng.choice(_PEOPLE).lower(),
        }
        if event["type"] == "login":
            event["device"] = rng.choice(["phone", "laptop"])
        elif event["type"] == "purchase":
            event |= {"amount": round(rng.uniform(5, 400), 2), "currency": "EUR"}
        else:
            event |= {"code": rng.choice([408, 429, 500]), "retried": rng.random() < 0.5}
        events.append(event)
    return events


def _user(rng: random.Random) -> Json:
    """A single object."""
    name = rng.choice(_PEOPLE)
    return {
        "id": rng.randint(1000, 9999),
        "name": name,
        "email": f"{name.lower()}{rng.randint(1, 99)}@example.com",
        "active": rng.random() < 0.8,
        "location": {"city": rng.choice(_CITIES), "postcode": str(rng.randint(10000, 99999))},
        "plan": rng.choice(["free", "team", "business"]),
        "seats": rng.randint(1, 50),
    }


_TOOLS: dict[str, tuple[Callable[[random.Random], Json], int]] = {
    "get_user": (_user, 140),
    "list_orders": (_orders, 25),
    "list_events": (_events, 20),
    "search_products": (_products, 15),
}


def demo_calls(seed: int = 0) -> Iterator[ToolCall]:
    rng = random.Random(seed)
    names = [name for name, (_, volume) in _TOOLS.items() for _ in range(volume)]
    rng.shuffle(names)
    for name in names:
        yield ToolCall(tool=name, output=dumps(_TOOLS[name][0](rng)), synthetic=True)
