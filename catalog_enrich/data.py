"""Synthetic supplier feeds with ground truth for Kestrel Lane Marketplace (fictional).

Every brand, supplier and product here is invented. Each SKU has *true* attribute
values; the supplier feed renders them messily (mixed units, codes, caps, promo text,
partial attribute columns) and sometimes contradicts itself. Ground truth records
what is observable, which supplier attribute values were corrupted (conflicts) and
which required attributes are not stated anywhere.
"""
from __future__ import annotations

import json
import random
from dataclasses import dataclass

import pandas as pd

from .schema import CANONICAL_NOUN, LEAVES, applicable_attributes, required_attributes

BRANDS = ["Quillon", "Brightmoor", "Vantrel", "Feldwick", "Corrabay", "Lumivex",
          "Tessmark", "Orrin & Pike", "Halverd", "Nimbrel"]

SUPPLIERS = {
    # name: (unit system, attr fill rate, conflict rate, style)
    "Northgate Wholesale": ("metric", 0.75, 0.06, "clean"),
    "Bayline Imports": ("imperial", 0.55, 0.08, "clean"),
    "Copperfield Direct": ("metric", 0.35, 0.08, "shouty"),
    "Larkspur Trading": ("metric", 0.65, 0.15, "codes"),
    "Marigold Supply": ("imperial", 0.25, 0.05, "sparse"),
}

NOUNS = {
    "Electronics > Storage > USB Flash Drives": ["USB Flash Drive", "USB Stick", "Pen Drive", "Thumb Drive"],
    "Electronics > Storage > External SSDs": ["Portable SSD", "External SSD", "External Solid State Drive"],
    "Electronics > Audio > Headphones": ["Wireless Headphones", "Over-Ear Headphones", "Noise Cancelling Headset", "Earbuds"],
    "Electronics > Audio > Bluetooth Speakers": ["Bluetooth Speaker", "Portable Speaker", "Wireless Speaker"],
    "Home & Kitchen > Kitchen Appliances > Blenders": ["Blender", "Smoothie Blender", "Countertop Blender"],
    "Home & Kitchen > Kitchen Appliances > Electric Kettles": ["Electric Kettle", "Cordless Kettle", "Water Kettle"],
    "Home & Kitchen > Cookware > Frying Pans": ["Frying Pan", "Skillet", "Fry Pan", "Saute Pan"],
    "Home & Kitchen > Bedding > Bed Sheets": ["Bed Sheet Set", "Sheet Set", "Fitted Sheet Set"],
    "Apparel > Tops > T-Shirts": ["T-Shirt", "Tee", "Crew Neck Tee", "Short Sleeve Shirt"],
    "Apparel > Footwear > Running Shoes": ["Running Shoes", "Trainers", "Running Sneakers", "Road Runners"],
    "Office > Paper > Notebooks": ["Notebook", "Journal", "Ruled Notebook", "Dotted Notebook"],
    "Pet Supplies > Dog > Dry Dog Food": ["Dry Dog Food", "Dog Kibble", "Adult Dog Food"],
}

FILLER = {
    "Electronics > Storage > USB Flash Drives": ["USB 3.2 interface with read speeds up to 150 MB/s.", "Keyring loop included.", "Plug and play, no drivers."],
    "Electronics > Storage > External SSDs": ["Transfer speeds up to 1050 MB/s over USB-C.", "Shock-resistant shell.", "Ships with USB-C cable."],
    "Electronics > Audio > Headphones": ["Up to 30 hours of playback.", "Bluetooth 5.3 with multipoint pairing.", "Soft memory-foam ear cushions."],
    "Electronics > Audio > Bluetooth Speakers": ["IPX7 waterproof.", "12-hour battery life.", "Pair two units for stereo sound."],
    "Home & Kitchen > Kitchen Appliances > Blenders": ["Six stainless steel blades crush ice.", "Pulse and three speed settings.", "Dishwasher-safe jug."],
    "Home & Kitchen > Kitchen Appliances > Electric Kettles": ["Auto shut-off and boil-dry protection.", "360-degree swivel base.", "Rapid boil."],
    "Home & Kitchen > Cookware > Frying Pans": ["Suitable for gas, electric and induction hobs.", "Oven safe.", "Riveted stay-cool handle."],
    "Home & Kitchen > Bedding > Bed Sheets": ["Deep pockets fit thick mattresses.", "Breathable and soft.", "Includes pillowcases."],
    "Apparel > Tops > T-Shirts": ["Fabric weight 180 g/m2.", "Machine washable.", "Regular fit, ribbed collar."],
    "Apparel > Footwear > Running Shoes": ["Cushioned midsole for road running.", "Breathable knit upper.", "Reflective heel tab."],
    "Office > Paper > Notebooks": ["100 gsm acid-free paper.", "Lay-flat binding.", "Ribbon bookmark and back pocket."],
    "Pet Supplies > Dog > Dry Dog Food": ["Complete food for adult dogs.", "Chicken as the first ingredient.", "No artificial colours."],
}


GENERIC_FILLER = ["Ships within 2 business days.", "1-year limited warranty.", "Gift-ready packaging.",
                  "Lightweight and easy to carry.", "Durable everyday design.", "Wireless convenience at home.",
                  "Compact size saves space."]


def _pools(rng: random.Random, leaf: str) -> dict:
    c = rng.choice
    p = {
        "Electronics > Storage > USB Flash Drives": lambda: {"capacity_gb": c([32, 64, 128, 256, 512]), "color": c(["black", "silver", "blue", "red"]), "pack_count": c([None, None, None, 2, 3])},
        "Electronics > Storage > External SSDs": lambda: {"capacity_gb": c([256, 512, 1000, 2000, 4000]), "color": c(["black", "grey", "blue", "silver"]), "dimensions_cm": c([(9.5, 5.0, 1.0), (11.0, 5.7, 1.0), (8.5, 5.4, 0.9)])},
        "Electronics > Audio > Headphones": lambda: {"color": c(["black", "white", "navy", "beige", "pink"])},
        "Electronics > Audio > Bluetooth Speakers": lambda: {"color": c(["black", "blue", "red", "green", "grey"]), "wattage_w": c([10, 20, 30, 40]), "dimensions_cm": c([(18.0, 7.0, 7.0), (21.0, 8.0, 8.0), (10.0, 10.0, 6.0)])},
        "Home & Kitchen > Kitchen Appliances > Blenders": lambda: {"volume_ml": c([600, 1000, 1500, 2000]), "wattage_w": c([300, 600, 1000, 1200]), "color": c(["black", "white", "silver", "red"])},
        "Home & Kitchen > Kitchen Appliances > Electric Kettles": lambda: {"volume_ml": c([1000, 1500, 1700]), "wattage_w": c([1800, 2200, 3000]), "material": c(["stainless steel", "glass", "plastic"]), "color": c([None, "black", "white", "silver"])},
        "Home & Kitchen > Cookware > Frying Pans": lambda: {"dimensions_cm": c([(20.0,), (24.0,), (28.0,), (30.0,)]), "material": c(["cast iron", "stainless steel", "aluminium", "carbon steel"])},
        "Home & Kitchen > Bedding > Bed Sheets": lambda: {"size": c(["Twin", "Full", "Queen", "King"]), "material": c(["cotton", "linen", "bamboo", "microfiber"]), "color": c(["white", "grey", "beige", "navy", "green"])},
        "Apparel > Tops > T-Shirts": lambda: {"size": c(["S", "M", "L", "XL", "XXL"]), "color": c(["black", "white", "navy", "grey", "red", "green"]), "material": c(["cotton", "polyester", "linen"]), "pack_count": c([None, None, 3, 5])},
        "Apparel > Footwear > Running Shoes": lambda: {"size": f"EU {c([39, 40, 41, 42, 43, 44, 45])}", "color": c(["black", "white", "blue", "grey", "pink"])},
        "Office > Paper > Notebooks": lambda: {"pack_count": c([1, 2, 3, 5, 10]), "dimensions_cm": c([(21.0, 14.8), (29.7, 21.0), (14.8, 10.5)]), "color": c([None, "black", "navy", "green"])},
        "Pet Supplies > Dog > Dry Dog Food": lambda: {"weight_kg": c([2, 5, 10, 12, 15])},
    }[leaf]()
    return {k: v for k, v in p.items() if v is not None}


COLOR_SURFACE = {"black": ["Black", "Jet Black", "Matte Black"], "white": ["White", "Snow White"],
                 "silver": ["Silver"], "grey": ["Grey", "Gray", "Charcoal Grey"],
                 "navy": ["Navy", "Navy Blue", "Midnight Blue"], "blue": ["Blue", "Sky Blue", "Cobalt"],
                 "red": ["Red", "Crimson"], "green": ["Green", "Sage Green", "Olive"],
                 "pink": ["Pink", "Blush Pink"], "beige": ["Beige", "Sand"]}
COLOR_CODE = {"black": "BLK", "white": "WHT", "silver": "SLV", "grey": "GRY", "navy": "NVY",
              "blue": "BLU", "red": "RD", "green": "GRN", "pink": "PNK", "beige": "BGE"}
MATERIAL_SURFACE = {"stainless steel": ["Stainless Steel", "SS304 Stainless Steel"], "cast iron": ["Cast Iron"],
                    "carbon steel": ["Carbon Steel"], "aluminium": ["Aluminium", "Aluminum", "Anodized Aluminum"],
                    "glass": ["Glass", "Borosilicate Glass"], "plastic": ["BPA-free Plastic", "Plastic"],
                    "cotton": ["100% Cotton", "Organic Cotton", "Cotton"], "polyester": ["Polyester"],
                    "linen": ["Linen"], "bamboo": ["Bamboo", "Bamboo Viscose"], "microfiber": ["Microfiber", "Microfibre"]}
SIZE_SURFACE = {"S": ["Size S", "Small", "(S)"], "M": ["Size M", "Medium", "(M)"], "L": ["Size L", "Large", "(L)"],
                "XL": ["Size XL", "X-Large", "(XL)"], "XXL": ["Size XXL", "2XL", "(XXL)"]}
EU_TO_US = {40: 7, 41: 8, 42: 9, 43: 10, 44: 11, 45: 12}


def _fmt(x: float) -> str:
    return f"{x:g}"


RARE_RATE = 0.04


def _rare(attr: str, value, rng: random.Random) -> str | None:
    """Long-tail spellings seen in real feeds; deliberately not all covered by the rules."""
    if attr == "capacity_gb" and value < 1000:
        return rng.choice([f"{value}G", f"{value} Gig", f"{value}-gigabyte"])
    if attr == "volume_ml" and value >= 1000:
        return rng.choice([f"{value / 1000:g} Ltr", f"{value / 1000:g}-litre"])
    if attr == "wattage_w":
        return rng.choice([f"{value}-watt", f"{value}Watt"])
    if attr == "color" and value in ("grey", "navy", "black"):
        return {"grey": "Charcoal", "navy": "Ink", "black": "Onyx"}[value]
    if attr == "material" and value == "stainless steel":
        return "Stainless"
    if attr == "weight_kg":
        return f"{value * 1000:g} grams"
    return None


def render(attr: str, value, units: str, rng: random.Random, column: bool = False, codes: bool = False,
           bare: bool = False) -> str:
    """Render a true value the way a supplier would write it."""
    c = rng.choice
    if not column and rng.random() < RARE_RATE:
        r = _rare(attr, value, rng)
        if r:
            return r
    if column and bare and attr in ("capacity_gb", "volume_ml", "wattage_w", "weight_kg"):
        if attr == "volume_ml" and rng.random() < 0.5:
            return f"{value / 1000:g}"  # litres without a unit
        return f"{value:g}"
    if attr == "color":
        if column and codes:
            return COLOR_CODE[value]
        return c(COLOR_SURFACE[value])
    if attr == "material":
        return c(MATERIAL_SURFACE[value])
    if attr == "size":
        if value in SIZE_SURFACE:
            return value if column else c(SIZE_SURFACE[value])
        if value.startswith("EU"):
            eu = int(value.split()[1])
            if units == "imperial" and eu in EU_TO_US:
                return f"US {EU_TO_US[eu]}"
            return c([value, f"Size {eu} EU", f"EU{eu}"])
        return value if column else c([value, f"{value} Size"])
    if attr == "capacity_gb":
        if value >= 1000 and rng.random() < 0.8:
            return c(["{}TB", "{} TB"]).format(_fmt(value / 1000))
        return c(["{}GB", "{} GB", "{}gb"]).format(value)
    if attr == "volume_ml":
        if units == "imperial":
            return f"{value / 29.5735:.1f} fl oz"
        if value >= 1000 and rng.random() < 0.6:
            return c(["{}L", "{} L", "{} Litre"]).format(_fmt(value / 1000))
        return c(["{}ml", "{} ml", "{} mL"]).format(value)
    if attr == "wattage_w":
        if value >= 1000 and rng.random() < 0.3:
            return f"{_fmt(value / 1000)}kW"
        return c(["{}W", "{} W", "{} Watts"]).format(value)
    if attr == "weight_kg":
        if units == "imperial":
            return f"{value * 2.20462:.1f} lb"
        return c(["{}kg", "{} kg", "{} KG"]).format(value)
    if attr == "pack_count":
        if value == 1:
            return c(["Single", "1 Pack", "Pack of 1"])
        return c(["Pack of {}", "{}-Pack", "Set of {}", "{} pcs"]).format(value)
    if attr == "dimensions_cm":
        if units == "imperial":
            parts = [f"{v / 2.54:.2f}".rstrip("0").rstrip(".") for v in value]
            return (parts[0] + " inch") if len(parts) == 1 else " x ".join(parts) + " in"
        parts = [_fmt(v) for v in value]
        return (parts[0] + c([" cm", "cm"])) if len(parts) == 1 else " x ".join(parts) + " cm"
    raise ValueError(attr)


def _wrong_value(rng: random.Random, leaf: str, attr: str, true):
    for _ in range(50):
        v = _pools(rng, leaf).get(attr)
        if v is not None and v != true:
            return v
    return None


@dataclass
class Generated:
    feed: pd.DataFrame
    truth: pd.DataFrame


def generate(n: int = 1200, seed: int = 7) -> Generated:
    rng = random.Random(seed)
    feed_rows, truth_rows = [], []
    sup_names = list(SUPPLIERS)
    for i in range(n):
        leaf = LEAVES[i % len(LEAVES)] if i < len(LEAVES) else rng.choice(LEAVES)
        supplier = rng.choice(sup_names)
        units, fill, conflict_rate, style = SUPPLIERS[supplier]
        brand = rng.choice(BRANDS)
        true = _pools(rng, leaf)
        noun = rng.choice(NOUNS[leaf])
        p_title = 0.35 if style == "sparse" else 0.6
        title_bits, desc_bits, cols, observable, conflicts = [], [], {}, {}, []
        for attr, val in true.items():
            r = rng.random()
            where = "title" if r < p_title else ("desc" if r < p_title + 0.3 else None)
            surface = render(attr, val, units, rng)
            if where == "title":
                title_bits.append(surface)
            elif where == "desc":
                desc_bits.append(f"{attr.split('_')[0].capitalize()}: {surface}.")
            in_col = rng.random() < fill
            if in_col:
                col_val = val
                if where is not None and rng.random() < conflict_rate:
                    wrong = _wrong_value(rng, leaf, attr, val)
                    if wrong is not None:
                        col_val = wrong
                        conflicts.append(attr)
                cols[attr] = render(attr, col_val, units, rng, column=True, codes=(style == "codes"),
                                    bare=(style == "sparse" and rng.random() < 0.5))
            if where is not None or in_col:
                observable[attr] = val
        rng.shuffle(title_bits)
        show_noun = not (style == "sparse" and rng.random() < 0.4)
        generic = rng.choice(["Wireless", "Portable", "Premium", "Everyday", "Classic", "Compact"])
        title = " ".join([brand] + ([generic] if rng.random() < 0.3 else []) + title_bits + ([noun] if show_noun else []))
        intro = (f"The {brand} {noun.lower()}." if rng.random() < (0.5 if style == "sparse" else 0.85)
                 else rng.choice([f"New from {brand}.", f"Quality product by {brand}.", f"{brand} everyday range."]))
        k = rng.choice([0, 0, 1, 2]) if style == "sparse" else rng.choice([1, 2, 2])
        desc_parts = [intro] + desc_bits + rng.sample(FILLER[leaf], k) + rng.sample(GENERIC_FILLER, 1)
        if leaf.endswith("Blenders") and rng.random() < 0.3:
            desc_parts.append("Bonus 600 ml to-go cup included.")  # distractor volume
        if leaf.endswith("Bluetooth Speakers") and rng.random() < 0.3:
            desc_parts.append("Charges in 3 hours with a 5W adapter.")  # distractor wattage
        if leaf.endswith("Headphones") and rng.random() < 0.3:
            desc_parts.append("Folds flat into the travel case.")
        rng.shuffle(desc_parts)
        description = " ".join(desc_parts)
        if style == "shouty":
            title = title.upper() + rng.choice([" - HOT SALE!!!", " BEST SELLER", " FREE SHIPPING", ""])
        sku = f"KLM-{i:05d}"
        feed_rows.append({"sku": sku, "supplier": supplier, "title": title, "description": description,
                          **{f"attr_{a}": cols.get(a, "") for a in
                             ["color", "size", "material", "capacity_gb", "volume_ml", "wattage_w",
                              "pack_count", "dimensions_cm", "weight_kg"]}})
        req = required_attributes(leaf)
        truth_rows.append({"sku": sku, "leaf": leaf, "brand": brand,
                           "true_attrs": json.dumps({k: list(v) if isinstance(v, tuple) else v for k, v in true.items()}),
                           "observable_attrs": json.dumps({k: list(v) if isinstance(v, tuple) else v for k, v in observable.items()}),
                           "conflicts": json.dumps(sorted(conflicts)),
                           "missing_required": json.dumps(sorted(a for a in req if a not in observable)),
                           "applicable": json.dumps(applicable_attributes(leaf))})
    return Generated(pd.DataFrame(feed_rows), pd.DataFrame(truth_rows))


def load_truth_attrs(cell: str) -> dict:
    d = json.loads(cell)
    return {k: tuple(v) if isinstance(v, list) else v for k, v in d.items()}
