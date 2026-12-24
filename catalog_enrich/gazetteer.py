"""Controlled vocabularies (canonical value -> surface forms)."""
from __future__ import annotations

COLORS: dict[str, list[str]] = {
    "black": ["black", "jet black", "matte black", "blk"],
    "white": ["white", "snow white", "wht"],
    "silver": ["silver", "slv"],
    "grey": ["grey", "gray", "charcoal grey", "charcoal gray", "gry"],
    "navy": ["navy", "navy blue", "midnight blue", "nvy"],
    "blue": ["blue", "sky blue", "cobalt", "blu"],
    "red": ["red", "crimson", "rd"],
    "green": ["green", "sage green", "olive", "grn"],
    "pink": ["pink", "blush pink", "pnk"],
    "beige": ["beige", "sand", "bge"],
}

MATERIALS: dict[str, list[str]] = {
    "stainless steel": ["stainless steel", "inox", "ss304"],
    "cast iron": ["cast iron", "cast-iron"],
    "carbon steel": ["carbon steel"],
    "aluminium": ["aluminium", "aluminum", "anodized aluminium", "anodized aluminum"],
    "glass": ["borosilicate glass", "glass"],
    "plastic": ["bpa-free plastic", "plastic"],
    "cotton": ["100% cotton", "organic cotton", "cotton"],
    "polyester": ["polyester", "poly"],
    "linen": ["linen", "flax linen"],
    "bamboo": ["bamboo", "bamboo viscose"],
    "microfiber": ["microfiber", "microfibre"],
}

APPAREL_SIZES = {
    "S": ["s", "small"], "M": ["m", "medium"], "L": ["l", "large"],
    "XL": ["xl", "x-large", "extra large"], "XXL": ["xxl", "2xl", "xx-large"],
}
BED_SIZES = ["Twin", "Full", "Queen", "King"]

# supplier colour codes are short; only accepted in structured attribute columns
COLOR_CODES = {"blk", "wht", "slv", "gry", "nvy", "blu", "rd", "grn", "pnk", "bge"}

PROMO_WORDS = ["hot sale", "best seller", "bestseller", "free shipping", "limited offer",
               "!!!", "100% genuine", "top quality", "new arrival", "sale"]
