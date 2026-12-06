"""
catalog_data.py — 64-SKU Womenswear Flagship Catalog (Maison Valois v3.0)
=========================================================================
- 4 Balanced Seasonal Worlds x 16 SKUs = 64 SKUs (48 Garments + 16 Handbags)
- Reuses all 40 existing SKU IDs/photos + adds 24 new SKUs (10 Winter, 4 City, 5 Evening, 5 Resort)
- 6D Deterministic Style Vector: [Material, Logo, Detail, Scale, Shine, Thermal Weight]
- Disjoint Showroom Splitter: Showroom A (32 SKUs) & Showroom B Holdout (32 unseen SKUs)
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Dict, List, Tuple, TypedDict

DATA_DIR = Path(__file__).resolve().parent / "data"
CATALOG_JSON_PATH = DATA_DIR / "catalog_v3.json"

SEASONAL_WORLDS = [
    "Winter & Knitwear",
    "City Tailoring & Day",
    "Evening & Gala",
    "Resort & Summer",
]

WORLD_DESCRIPTIONS: Dict[str, str] = {
    "Winter & Knitwear": "Heavy cashmere, double-face wool, shearling, and structured cold-weather leather goods.",
    "City Tailoring & Day": "Sharp Parisian tailoring, rainwear, architectural day dresses, and everyday totes.",
    "Evening & Gala": "Velvet boleros, metallic silk gowns, crystal-cuff shirts, and jeweled evening clutches.",
    "Resort & Summer": "Hand-loomed Riviera linen, airy silk chiffon, raffia baskets, and warm-weather palettes.",
}

DEPARTMENTS = [
    "Outerwear",
    "Tailoring & Tops",
    "Dresses & Gowns",
    "Trousers & Skirts",
    "Handbags",
]

TRAIT_NAMES = [
    "Material Tier",
    "Logo Prominence",
    "Detail Complexity",
    "Scale / Proportion",
    "Shine Index",
    "Thermal Weight",
]


class ShowroomPlan(TypedDict):
    seed: int
    showroom_a: Dict[str, List[str]]
    showroom_b: Dict[str, List[str]]
    showroom_a_all: List[str]
    showroom_b_all: List[str]


class OccasionSpec(TypedDict):
    worlds: List[str]
    brief: str


OCCASION_SCENARIOS: Dict[str, OccasionSpec] = {
    "Open Flagship (Browse Any World Freely)": {
        "worlds": [],
        "brief": "Explore all 4 seasonal worlds below and pick 5 pieces you genuinely love — zero forced clicks.",
    },
    "December Winter & Knitwear Focus": {
        "worlds": ["Winter & Knitwear"],
        "brief": "Scenario: You are curating a warm December winter wardrobe of cozy knits, coats, and structured bags.",
    },
    "Paris Autumn Work-to-Dinner": {
        "worlds": ["City Tailoring & Day", "Winter & Knitwear"],
        "brief": "Scenario: You are building a refined Paris city capsule for crisp days and weekday dinners.",
    },
    "Avenue Montaigne Gala & Evening": {
        "worlds": ["Evening & Gala"],
        "brief": "Scenario: You are dressing for black-tie Paris charity galas, private vernissages, and cocktail evenings.",
    },
    "Riviera Holiday Escape": {
        "worlds": ["Resort & Summer"],
        "brief": "Scenario: You are packing for a sunny winter-sun escape to St. Barths or the French Riviera.",
    },
}


def _pair(a: str, b: str) -> Tuple[str, str]:
    return (a, b) if a <= b else (b, a)


PPMI_PAIRS: Dict[Tuple[str, str], float] = {
    _pair("Long Coat", "Structured Tote"): 0.96,
    _pair("Long Coat", "Top-Handle Bag"): 0.88,
    _pair("Long Coat", "Knitwear"): 0.92,
    _pair("Long Coat", "Tailored Trouser"): 0.85,
    _pair("Knitwear", "Tailored Trouser"): 0.90,
    _pair("Knitwear", "Winter Skirt"): 0.92,
    _pair("Knitwear", "Structured Tote"): 0.86,
    _pair("Knitwear", "Woven Shoulder Bag"): 0.84,
    _pair("Tailored Blazer", "Tailored Trouser"): 0.94,
    _pair("Tailored Blazer", "Tailored Skirt"): 0.92,
    _pair("Tailored Blazer", "Structured Tote"): 0.88,
    _pair("Tailored Blazer", "Top-Handle Bag"): 0.90,
    _pair("Day Dress", "Top-Handle Bag"): 0.92,
    _pair("Day Dress", "Long Coat"): 0.88,
    _pair("Day Dress", "Structured Tote"): 0.84,
    _pair("Evening Jacket", "Evening Clutch"): 0.98,
    _pair("Evening Jacket", "Exotic Mini"): 0.93,
    _pair("Evening Jacket", "Evening Skirt"): 0.91,
    _pair("Evening Jacket", "Evening Trouser"): 0.90,
    _pair("Evening Gown", "Evening Clutch"): 0.98,
    _pair("Evening Gown", "Exotic Mini"): 0.92,
    _pair("Cocktail Dress", "Exotic Mini"): 0.95,
    _pair("Cocktail Dress", "Evening Clutch"): 0.92,
    _pair("Evening Top", "Evening Skirt"): 0.94,
    _pair("Evening Top", "Evening Trouser"): 0.92,
    _pair("Technical Outerwear", "Travel Bag"): 0.88,
    _pair("Technical Outerwear", "Statement Trouser"): 0.86,
    _pair("Technical Outerwear", "Signature Crossbody"): 0.88,
    _pair("Bomber Jacket", "Signature Crossbody"): 0.92,
    _pair("Bomber Jacket", "Statement Skirt"): 0.86,
    _pair("Statement Top", "Statement Trouser"): 0.90,
    _pair("Statement Top", "Travel Bag"): 0.85,
    _pair("Statement Top", "Signature Crossbody"): 0.88,
    _pair("Statement Dress", "Signature Crossbody"): 0.94,
    _pair("Resort Coat", "Resort Dress"): 0.92,
    _pair("Resort Coat", "Resort Basket"): 0.88,
    _pair("Resort Dress", "Resort Basket"): 0.96,
    _pair("Resort Dress", "Woven Shoulder Bag"): 0.91,
    _pair("Resort Shirt", "Resort Skirt"): 0.90,
    _pair("Resort Shirt", "Resort Trouser"): 0.92,
    _pair("Silk Blouse", "Resort Skirt"): 0.92,
    _pair("Silk Blouse", "Tailored Skirt"): 0.90,
    _pair("Silk Blouse", "Woven Shoulder Bag"): 0.88,
}


def get_ppmi_lift(subcat_a: str, subcat_b: str) -> float:
    if subcat_a == subcat_b:
        return 0.0
    return PPMI_PAIRS.get(_pair(subcat_a, subcat_b), 0.20)


# 64 Womenswear SKUs: 4 Seasonal Worlds x 16 SKUs (12 Garments + 4 Handbags per world)
# Vector = [Material Tier, Logo Prominence, Detail Complexity, Scale/Proportion, Shine Index, Thermal Weight]
RAW_CATALOG_ROWS = [
    # ==========================================================================
    # WORLD 1: WINTER & KNITWEAR (16 SKUs: 12 Garments + 4 Handbags)
    # ==========================================================================
    ("MV-OUT-101", "Double-Face Cashmere Overcoat", "Outerwear", "Long Coat", "quiet", "Winter & Knitwear", "Scottish Highlands", "Charcoal Slate", "Unlined hand-finished double-face cashmere, zero visible branding.", [5, 1, 1, 5, 1, 5], 9800, "long_coat", "#F6F4F0", "#2A2927", "#7A7267", "B1-R02", 3, 4, "woman wearing charcoal wool overcoat minimal fashion portrait"),
    ("MV-WIN-501", "Belted Camel-Hair Wrap Coat", "Outerwear", "Long Coat", "quiet", "Winter & Knitwear", "Milanese Tailoring", "Warm Camel", "Sumptuous brushed camel-hair robe coat with generous shawl collar.", [5, 1, 2, 5, 1, 5], 8400, "long_coat", "#F7F3EC", "#A67C52", "#4A3520", "B1-W01", 3, 5, "woman camel wool wrap coat winter luxury fashion editorial"),
    ("MV-WIN-502", "Shearling-Trimmed Atelier Coat", "Outerwear", "Evening Jacket", "gala", "Winter & Knitwear", "Paris Atelier", "Espresso Shearling", "Plush cropped lambskin shearling coat built for freezing evening air.", [5, 1, 4, 3, 2, 5], 11200, "cropped_gala", "#1E1815", "#4A3728", "#D6C5B3", "B1-W02", 2, 6, "woman luxury brown shearling fur trim winter coat fashion"),
    ("MV-WIN-503", "Quilted Monogram Down Puffer", "Outerwear", "Technical Outerwear", "mono", "Winter & Knitwear", "Milanese Tailoring", "Onyx Jacquard", "Goose-down architectural puffer woven in subtle tonal house monogram.", [4, 4, 3, 4, 3, 5], 5400, "anorak", "#14161A", "#2B303A", "#CBD5E1", "B1-W03", 4, 4, "woman luxury black quilted puffer jacket winter fashion editorial"),
    ("MV-TOP-104", "Fine-Gauge Unbranded Cashmere Knit", "Tailoring & Tops", "Knitwear", "quiet", "Winter & Knitwear", "Scottish Highlands", "Oatmeal Heather", "Whisper-light 4-ply cashmere crewneck with seamless shoulder knit.", [5, 1, 1, 3, 1, 5], 2400, "knit_sweater", "#F6F3EE", "#B5A898", "#5C5348", "B1-K07", 5, 4, "woman beige cashmere sweater minimalist fashion"),
    ("MV-TOP-303", "Embroidered Crest Heavy Cotton Hoodie", "Tailoring & Tops", "Statement Top", "mono", "Winter & Knitwear", "Milanese Tailoring", "Ecru / Navy", "Boxy heavyweight fleece-backed hoodie with chain-stitched house crest.", [3, 5, 3, 3, 2, 4], 1950, "monogram_hoodie", "#F0F2F5", "#273C5A", "#1B263B", "B1-M09", 5, 5, "woman oversized designer hoodie streetwear fashion"),
    ("MV-TOP-304", "Jacquard Monogram Fine Cardigan", "Tailoring & Tops", "Knitwear", "mono", "Winter & Knitwear", "Milanese Tailoring", "Camel / Espresso", "Cozy structured wool-cashmere cardigan with subtle tonal jacquard weave.", [4, 3, 3, 3, 2, 4], 2850, "knit_sweater", "#F2EDE4", "#7C5E3C", "#2C1E10", "B1-M10", 3, 9, "woman patterned knit cardigan luxury fashion editorial"),
    ("MV-WIN-504", "Ribbed Merino Turtleneck Sweater", "Tailoring & Tops", "Knitwear", "resort", "Winter & Knitwear", "Scottish Highlands", "Cream Ivory", "Chunky fisherman-ribbed merino turtleneck built for cozy winter layering.", [5, 1, 2, 3, 1, 5], 2150, "knit_sweater", "#FAF7F2", "#DED6C8", "#6B5E4F", "B1-W04", 5, 3, "woman cream chunky knit turtleneck sweater winter editorial"),
    ("MV-DRS-305", "Jacquard Monogram Knit Mini Dress", "Dresses & Gowns", "Statement Dress", "mono", "Winter & Knitwear", "Milanese Tailoring", "Slate Jacquard", "Heavyweight structured wool-knit mini dress in repeating tonal weave.", [3, 4, 4, 2, 3, 4], 3600, "monogram_dress", "#EEF0F3", "#4B5563", "#111827", "B1-M07", 3, 7, "woman patterned knit mini dress fashion model"),
    ("MV-WIN-505", "Cashmere Cable-Knit Midi Dress", "Dresses & Gowns", "Day Dress", "quiet", "Winter & Knitwear", "Scottish Highlands", "Heather Taupe", "Enveloping 6-ply cashmere cable-knit dress with tall ribbed collar.", [5, 1, 3, 4, 1, 5], 4400, "maxi_dress", "#F5F2EC", "#9C8F80", "#4A4238", "B1-W05", 3, 5, "woman beige knitted sweater midi dress winter fashion"),
    ("MV-BTM-107", "High-Waist Wool Wide-Leg Trousers", "Trousers & Skirts", "Tailored Trouser", "quiet", "Winter & Knitwear", "Milanese Tailoring", "Espresso Wool", "Heavy double-pleated virgin wool trousers with warm full drape.", [4, 1, 1, 5, 1, 4], 2100, "wide_trouser", "#F6F4F1", "#3D332D", "#8B7D72", "B1-T05", 5, 4, "woman wide leg tailored wool trousers minimalist fashion"),
    ("MV-WIN-506", "Brushed Wool-Flannel Midi Skirt", "Trousers & Skirts", "Winter Skirt", "quiet", "Winter & Knitwear", "Paris Atelier", "Charcoal Flannel", "Warm A-line brushed flannel midi skirt tailored for boots and knits.", [4, 1, 2, 4, 1, 4], 2250, "pleated_skirt", "#F2F2F0", "#3B3B3B", "#8C8C8C", "B1-W06", 4, 6, "woman charcoal grey wool midi skirt winter fashion outfit"),
    ("MV-WIN-507", "Suede & Shearling Winter Tote", "Handbags", "Structured Tote", "quiet", "Winter & Knitwear", "Florence Leathercraft", "Chestnut Suede", "Velvety calf suede winter tote edged in natural curly shearling.", [5, 1, 2, 4, 1, 5], 5400, "tote", "#F7F3ED", "#7B4F2C", "#E8DCCB", "B2-W01", 3, 5, "brown suede shearling tote handbag luxury winter fashion"),
    ("MV-WIN-508", "Quilted Velvet Chain Shoulder Bag", "Handbags", "Top-Handle Bag", "gala", "Winter & Knitwear", "Paris Atelier", "Deep Plum Velvet", "Plush diamond-quilted silk velvet bag with brushed antique-gold chain.", [5, 2, 4, 2, 3, 4], 5900, "mini_bag", "#21121B", "#4C1D3D", "#D4AF37", "B2-W02", 2, 7, "dark velvet quilted chain shoulder bag luxury handbag"),
    ("MV-WIN-509", "Shearling-Trim Monogram Bucket Bag", "Handbags", "Signature Crossbody", "mono", "Winter & Knitwear", "Florence Leathercraft", "Espresso / Cream", "Structured jacquard winter bucket bag trimmed in warm cream shearling.", [4, 4, 3, 3, 2, 5], 4200, "curved_crossbody", "#F4EFE8", "#5A4230", "#E8DFD1", "B2-W03", 3, 6, "luxury leather shearling bucket bag winter handbag"),
    ("MV-WIN-510", "Cognac Saddle-Leather Winter Hobo", "Handbags", "Woven Shoulder Bag", "resort", "Winter & Knitwear", "Florence Leathercraft", "Rich Cognac", "Thick full-grain saddle leather slouchy hobo made to pair with wool coats.", [5, 1, 2, 4, 2, 4], 4700, "curved_crossbody", "#F6F1EA", "#8C4A27", "#3D1E0E", "B2-W04", 4, 4, "cognac brown leather hobo shoulder bag luxury fashion"),

    # ==========================================================================
    # WORLD 2: CITY TAILORING & DAY (16 SKUs: 12 Garments + 4 Handbags)
    # ==========================================================================
    ("MV-OUT-102", "Storm-Gabardine Architectural Trench", "Outerwear", "Long Coat", "quiet", "City Tailoring & Day", "Paris Atelier", "Stone Taupe", "Matte hydro-treated cotton gabardine with sculpted horn buttons.", [4, 1, 2, 5, 1, 3], 5200, "trench", "#F5F3EE", "#6B655B", "#3D3830", "B1-R04", 4, 6, "woman beige trench coat luxury fashion editorial"),
    ("MV-OUT-301", "Lacquered Monogram Rain Anorak", "Outerwear", "Technical Outerwear", "mono", "City Tailoring & Day", "Milanese Tailoring", "Cobalt Patent", "High-gloss technical lacquer anorak with all-over house crest.", [4, 4, 3, 3, 5, 3], 4100, "anorak", "#0E1C2D", "#1E3A5F", "#90E0EF", "B1-M05", 3, 8, "woman glossy blue rain jacket streetwear editorial"),
    ("MV-OUT-302", "Jacquard Crest Silk-Tech Bomber", "Outerwear", "Bomber Jacket", "mono", "City Tailoring & Day", "Milanese Tailoring", "Navy Jacquard", "Signature house-monogram silk-tech blouson with satin sheen.", [4, 5, 3, 2, 4, 3], 4400, "bomber", "#161B2E", "#283558", "#D4C5A9", "B1-M02", 4, 7, "woman patterned bomber jacket luxury street fashion"),
    ("MV-TOP-103", "Sculpted Silk-Wool Atelier Blazer", "Tailoring & Tops", "Tailored Blazer", "quiet", "City Tailoring & Day", "Paris Atelier", "Noir Matte", "Cinch-waist blazer in featherweight matte silk-wool crepe.", [5, 1, 2, 3, 2, 3], 4900, "sculpted_jacket", "#F7F6F4", "#1C1C1C", "#8C857B", "B1-R01", 2, 3, "woman black tailored blazer minimalist editorial"),
    ("MV-CTY-601", "Double-Breasted Pinstripe Blazer", "Tailoring & Tops", "Tailored Blazer", "quiet", "City Tailoring & Day", "Milanese Tailoring", "Midnight Chalkstripe", "Sharp power-shoulder virgin wool blazer with fine chalk pinstripes.", [5, 1, 2, 4, 1, 3], 4600, "sculpted_jacket", "#F4F5F7", "#1E2433", "#94A3B8", "B1-C01", 3, 5, "woman navy pinstripe double breasted blazer luxury fashion"),
    ("MV-CTY-602", "Crisp Poplin Tie-Neck Atelier Shirt", "Tailoring & Tops", "Silk Blouse", "resort", "City Tailoring & Day", "Paris Atelier", "Optic White", "Architectural cotton-silk poplin blouse with elongated lavallière tie.", [4, 1, 2, 3, 2, 2], 1850, "silk_blouse", "#FAFAFA", "#E5E7EB", "#4B5563", "B1-C02", 5, 4, "woman white tie neck bow blouse chic parisian fashion"),
    ("MV-DRS-105", "Matte Crepe Column Midi Dress", "Dresses & Gowns", "Day Dress", "quiet", "City Tailoring & Day", "Paris Atelier", "Obsidian Matte", "Fluid architectural column dress in heavyweight matte silk crepe.", [5, 1, 1, 4, 1, 3], 4600, "slip_dress", "#F5F5F4", "#1F1F1F", "#78736A", "B1-D02", 3, 5, "woman black minimalist midi dress studio fashion"),
    ("MV-DRS-106", "Architectural Virgin-Wool Shift Dress", "Dresses & Gowns", "Day Dress", "quiet", "City Tailoring & Day", "Milanese Tailoring", "Warm Greige", "Clean-lined structured wool shift with concealed tonal zip.", [4, 1, 1, 3, 1, 3], 3700, "cocktail_dress", "#F4F1EC", "#8A8175", "#3E3831", "B1-D04", 4, 8, "woman minimalist beige shift dress fashion portrait"),
    ("MV-DRS-306", "Logo-Belt Technical Poplin Shirtdress", "Dresses & Gowns", "Statement Dress", "mono", "City Tailoring & Day", "Paris Atelier", "Crisp Navy", "Structured technical poplin dress cinched with bold gold MV buckle.", [4, 4, 3, 4, 3, 2], 3950, "monogram_dress", "#ECEFF4", "#24344D", "#C5A059", "B1-M08", 3, 10, "woman navy blue belted midi shirt dress fashion"),
    ("MV-BTM-108", "Matte Tailored Cigarette Pant", "Trousers & Skirts", "Tailored Trouser", "quiet", "City Tailoring & Day", "Paris Atelier", "Noir Matte", "Precision-cut ankle-grazing grain-de-poudre tailored trouser.", [4, 1, 2, 4, 1, 3], 1950, "wide_trouser", "#F4F4F4", "#222222", "#757575", "B1-T06", 4, 5, "woman black tailored slim trousers minimalist outfit"),
    ("MV-BTM-307", "Monogram Twill Tailored Cargo Pant", "Trousers & Skirts", "Statement Trouser", "mono", "City Tailoring & Day", "Milanese Tailoring", "Khaki Monogram", "Relaxed technical twill cargo trousers finished in jacquard weave.", [3, 5, 4, 5, 2, 3], 2450, "cargo_trouser", "#F2F0EA", "#5C5647", "#2A261E", "B1-M12", 4, 7, "woman beige luxury cargo pants streetwear editorial"),
    ("MV-CTY-603", "Structured Crepe Pencil Midi Skirt", "Trousers & Skirts", "Tailored Skirt", "quiet", "City Tailoring & Day", "Paris Atelier", "Warm Espresso", "High-waisted architectural wool-crepe pencil skirt with back vent.", [4, 1, 1, 4, 1, 3], 1900, "column_skirt", "#F5F3F0", "#4A3B32", "#9A8B80", "B1-C03", 4, 5, "woman tailored midi pencil skirt brown luxury fashion"),
    ("MV-BAG-109", "Matte Box-Calfskin Quiet Tote", "Handbags", "Structured Tote", "quiet", "City Tailoring & Day", "Florence Leathercraft", "Étoupe Matte", "Supple unbranded box calfskin tote with tonal hand-waxed stitch.", [5, 1, 1, 4, 2, 3], 5800, "tote", "#F5F3EF", "#5A534B", "#2F2A25", "B2-S11", 3, 4, "minimalist taupe leather tote bag luxury woman"),
    ("MV-BAG-110", "Unbranded Grained Top-Handle Bag", "Handbags", "Top-Handle Bag", "quiet", "City Tailoring & Day", "Florence Leathercraft", "Noir Grained", "Architectural top-handle silhouette with concealed palladium clasp.", [5, 1, 2, 2, 1, 3], 6200, "mini_bag", "#F5F5F4", "#232323", "#858585", "B2-S12", 2, 5, "black structured leather handbag minimalist woman"),
    ("MV-BAG-310", "Patent Crest Curved Crossbody", "Handbags", "Signature Crossbody", "mono", "City Tailoring & Day", "Florence Leathercraft", "Crimson Patent", "Mirror-patent sculpted flap crossbody with bold antique-gold MV clasp.", [4, 5, 4, 2, 5, 3], 4300, "curved_crossbody", "#240C10", "#7F1D1D", "#FBBF24", "B2-S01", 2, 6, "red glossy leather crossbody bag luxury woman"),
    ("MV-CTY-604", "Pebbled-Calfskin Atelier Satchel", "Handbags", "Top-Handle Bag", "resort", "City Tailoring & Day", "Florence Leathercraft", "Slate Blue Calf", "Soft structured day satchel in matte Italian pebbled calfskin.", [5, 1, 2, 3, 1, 3], 5100, "tote", "#F1F4F8", "#475569", "#1E293B", "B2-C01", 3, 4, "blue grey pebbled leather satchel handbag luxury woman"),

    # ==========================================================================
    # WORLD 3: EVENING & GALA (16 SKUs: 12 Garments + 4 Handbags)
    # ==========================================================================
    ("MV-OUT-201", "Micro-Sequin Gold Bouclé Jacket", "Outerwear", "Evening Jacket", "gala", "Evening & Gala", "Paris Atelier", "Champagne Gold", "Hand-stitched micro-sequin bouclé cropped for gala evenings.", [5, 2, 5, 1, 5, 3], 8600, "cropped_gala", "#1D1710", "#8B6914", "#F5D76E", "B1-G01", 2, 5, "woman gold sequin jacket evening fashion portrait"),
    ("MV-OUT-202", "Pavé-Crystal Velvet Evening Bolero", "Outerwear", "Evening Jacket", "gala", "Evening & Gala", "Paris Atelier", "Midnight Ink", "Silk velvet evening bolero edged in hand-set pavé crystals.", [5, 1, 5, 2, 4, 3], 7900, "cropped_gala", "#121521", "#1F2640", "#E2E8F0", "B1-G03", 1, 28, "woman black velvet evening jacket luxury fashion"),
    ("MV-EVE-701", "Floor-Length Silk Velvet Opera Cape", "Outerwear", "Evening Jacket", "gala", "Evening & Gala", "Paris Atelier", "Obsidian Velvet", "Dramatic silk-velvet evening cape lined in luminous duchesse satin.", [5, 1, 3, 5, 3, 4], 9400, "cape_coat", "#121216", "#23232C", "#D4C5A9", "B1-E01", 2, 7, "woman black velvet evening opera cape luxury red carpet"),
    ("MV-TOP-203", "Beaded Silk-Duchesse Evening Bustier", "Tailoring & Tops", "Evening Top", "gala", "Evening & Gala", "Paris Atelier", "Bordeaux Satin", "Structured duchesse satin bodice hand-embroidered with glass beads.", [5, 1, 5, 1, 5, 2], 5800, "evening_corset", "#230B14", "#5C162E", "#F4E3B2", "B1-G05", 2, 6, "woman satin corset top glamorous evening fashion"),
    ("MV-TOP-204", "Crystal-Cuff Silk Tuxedo Shirt", "Tailoring & Tops", "Evening Top", "gala", "Evening & Gala", "Paris Atelier", "Luminous Pearl", "Fluid silk-satin evening shirt with pavé crystal French cuffs.", [5, 1, 4, 3, 4, 2], 3400, "silk_blouse", "#191B22", "#3A3F4B", "#E2E8F0", "B1-G06", 3, 5, "woman white satin dress shirt evening fashion"),
    ("MV-DRS-205", "Liquid Metallic Silk Gala Gown", "Dresses & Gowns", "Evening Gown", "gala", "Evening & Gala", "Paris Atelier", "Molten Silver", "Floor-sweeping bias-cut lamé silk gown with dramatic draped train.", [5, 1, 4, 5, 5, 2], 14500, "evening_gown", "#11141B", "#3B4252", "#E5E9F0", "VLT-G1", 1, 32, "woman silver metallic evening gown red carpet fashion"),
    ("MV-DRS-206", "Crystal-Draped Velvet Cocktail Mini", "Dresses & Gowns", "Cocktail Dress", "gala", "Evening & Gala", "Milanese Tailoring", "Noir Velvet", "Sculpted velvet cocktail mini framed with cascading crystal strands.", [4, 1, 5, 1, 4, 3], 6400, "cocktail_dress", "#18151A", "#2E2533", "#F0D9B5", "B1-G08", 2, 6, "woman black sparkly cocktail dress evening fashion"),
    ("MV-EVE-702", "Bias-Cut Midnight Silk Slip Gown", "Dresses & Gowns", "Evening Gown", "quiet", "Evening & Gala", "Paris Atelier", "Midnight Navy", "Minimalist floor-length liquid silk satin gown with low draped back.", [5, 1, 2, 5, 4, 2], 7800, "slip_dress", "#0F172A", "#1E293B", "#CBD5E1", "B1-E02", 2, 5, "woman dark navy silk satin long slip evening gown fashion"),
    ("MV-EVE-703", "Draped Satin One-Shoulder Cocktail Dress", "Dresses & Gowns", "Cocktail Dress", "resort", "Evening & Gala", "Milanese Tailoring", "Emerald Satin", "Sculpted architectural emerald duchesse cocktail dress with asymmetric fold.", [5, 1, 3, 2, 4, 2], 5600, "cocktail_dress", "#0B2219", "#14532D", "#D4AF37", "B1-E03", 3, 6, "woman emerald green satin cocktail dress evening fashion"),
    ("MV-BTM-207", "Hand-Embroidered Sequin Column Skirt", "Trousers & Skirts", "Evening Skirt", "gala", "Evening & Gala", "Paris Atelier", "Gilded Onyx", "High-slit evening column skirt layered in mirrored paillettes.", [4, 2, 5, 4, 5, 2], 4900, "column_skirt", "#141414", "#2B261C", "#D4AF37", "B1-G11", 3, 5, "woman sequin long skirt glamorous evening outfit"),
    ("MV-BTM-208", "Silk-Satin Tuxedo Evening Trouser", "Trousers & Skirts", "Evening Trouser", "gala", "Evening & Gala", "Paris Atelier", "Noir Gloss", "Fluid silk-satin tuxedo pant finished with luminous side galon.", [5, 1, 3, 5, 4, 2], 3200, "wide_trouser", "#16161B", "#262632", "#CBD5E1", "B1-G12", 2, 8, "woman black satin trousers evening fashion"),
    ("MV-BTM-308", "Glossy Patent Crest A-Line Mini Skirt", "Trousers & Skirts", "Statement Skirt", "mono", "Evening & Gala", "Paris Atelier", "Crimson Patent", "Mirror-patent leather A-line mini finished with bold gold MV hardware.", [4, 5, 3, 1, 5, 3], 3100, "mini_skirt", "#240C10", "#7F1D1D", "#FBBF24", "B1-M14", 3, 6, "woman red leather mini skirt fashion editorial"),
    ("MV-BAG-209", "Silk Satin Jewel-Clasp Minaudière", "Handbags", "Evening Clutch", "gala", "Evening & Gala", "Paris Atelier", "Bordeaux Crystal", "Hard-shell silk satin clutch crowned with a faceted jewel clasp.", [4, 1, 4, 1, 5, 2], 6900, "clutch", "#230B14", "#5C162E", "#F4E3B2", "VLT-08", 2, 4, "luxury crystal evening clutch bag fashion woman"),
    ("MV-BAG-210", "Glazed Exotic Evening Mini Bag", "Handbags", "Exotic Mini", "gala", "Evening & Gala", "Florence Leathercraft", "Obsidian Glaze", "Mirror-glazed alligator top-handle mini bag with pale gold charms.", [5, 2, 4, 1, 5, 2], 17800, "mini_bag", "#141414", "#262626", "#D4AF37", "VLT-01", 1, 26, "glossy black mini handbag gold hardware woman"),
    ("MV-EVE-704", "Metallic Mesh Crystal-Strap Pouch", "Handbags", "Evening Clutch", "gala", "Evening & Gala", "Milanese Tailoring", "Liquid Silver", "Fluid silver chainmail evening pouch with knotted crystal handle.", [4, 1, 4, 1, 5, 2], 4200, "clutch", "#181B22", "#64748B", "#F1F5F9", "B2-E01", 3, 5, "silver metallic crystal mesh evening pouch handbag luxury"),
    ("MV-EVE-705", "Satin Frame Micro Evening Bag", "Handbags", "Exotic Mini", "quiet", "Evening & Gala", "Paris Atelier", "Champagne Silk", "Minimalist structured silk-satin evening frame bag with brushed gold bar.", [5, 1, 2, 1, 4, 2], 4800, "mini_bag", "#FAF6EE", "#D6C5A9", "#8C734B", "B2-E02", 3, 4, "champagne satin mini evening handbag luxury minimalist"),

    # ==========================================================================
    # WORLD 4: RESORT & SUMMER (16 SKUs: 12 Garments + 4 Handbags)
    # ==========================================================================
    ("MV-OUT-401", "Silk-Organza Flowing Duster Cape", "Outerwear", "Resort Coat", "resort", "Resort & Summer", "Milanese Tailoring", "Champagne Mist", "Translucent silk-organza evening duster that catches summer light.", [4, 1, 2, 5, 3, 1], 4800, "cape_coat", "#FAF7F2", "#D8CBB8", "#7E6F5B", "B1-S01", 2, 9, "woman flowing beige silk kimono duster coat fashion"),
    ("MV-OUT-402", "Belted Ivory Riviera Linen Coat", "Outerwear", "Resort Coat", "resort", "Resort & Summer", "Milanese Tailoring", "Warm Ivory", "Unstructured Italian linen coat with soft tonal waist tie.", [4, 1, 2, 4, 2, 2], 4200, "long_coat", "#FBF9F4", "#DDD4C4", "#7C705E", "B1-S02", 3, 11, "woman white linen coat summer luxury fashion"),
    ("MV-TOP-403", "Hand-Loomed Riviera Linen Shirt", "Tailoring & Tops", "Resort Shirt", "resort", "Resort & Summer", "Milanese Tailoring", "Riviera Ivory", "Relaxed Italian linen overshirt with mother-of-pearl buttons.", [4, 1, 2, 3, 2, 1], 1650, "linen_shirt", "#FAF6EE", "#DFD3BE", "#7A6A53", "B1-S04", 5, 4, "woman white linen shirt resort fashion"),
    ("MV-TOP-404", "Liquid Silk-Charmeuse Draped Blouse", "Tailoring & Tops", "Silk Blouse", "resort", "Resort & Summer", "Paris Atelier", "Pearl Ivory", "Bias-cut luminous silk-charmeuse blouse with soft fluid collar.", [5, 1, 2, 2, 4, 2], 2350, "silk_blouse", "#F8F6F1", "#E7DFD1", "#9C7E3B", "B1-S07", 4, 7, "woman champagne silk blouse elegant fashion portrait"),
    ("MV-RST-801", "Crochet Open-Knit Riviera Tunic", "Tailoring & Tops", "Resort Shirt", "resort", "Resort & Summer", "Milanese Tailoring", "Sunlit Ecru", "Hand-crocheted organic cotton open-knit resort tunic for seaside afternoons.", [4, 1, 4, 3, 1, 1], 2100, "knit_sweater", "#FBF8F1", "#D8C8AE", "#7A6648", "B1-S11", 4, 4, "woman cream crochet knit summer resort tunic luxury fashion"),
    ("MV-DRS-405", "Sunburst-Pleated Silk Chiffon Kaftan", "Dresses & Gowns", "Resort Dress", "resort", "Resort & Summer", "Milanese Tailoring", "Sunset Amber", "Luminous pleated silk chiffon kaftan designed for Riviera evenings.", [4, 2, 3, 5, 4, 1], 4500, "kaftan", "#291827", "#7C2D52", "#FDBA74", "B1-S06", 2, 4, "woman flowing orange silk dress resort fashion"),
    ("MV-DRS-406", "Hand-Loomed Ivory Linen Maxi Dress", "Dresses & Gowns", "Resort Dress", "resort", "Resort & Summer", "Milanese Tailoring", "Sand Ivory", "Floor-length Italian linen maxi with restrained hemstitch detailing.", [4, 1, 2, 5, 2, 1], 3900, "maxi_dress", "#FAF6EE", "#D5C6AE", "#7A6A53", "B1-S03", 3, 6, "woman white linen maxi dress summer editorial"),
    ("MV-RST-802", "Silk Foulard-Print Halter Midi Dress", "Dresses & Gowns", "Resort Dress", "mono", "Resort & Summer", "Paris Atelier", "Azure / Gold Print", "Breezy silk twill halter dress patterned with archival Riviera scarves.", [5, 4, 4, 4, 3, 1], 4700, "maxi_dress", "#EFF6FF", "#1D4ED8", "#D97706", "B1-S12", 3, 5, "woman blue printed silk scarf halter midi summer resort dress"),
    ("MV-RST-803", "Tiered Cotton-Voile Sundress", "Dresses & Gowns", "Resort Dress", "resort", "Resort & Summer", "Milanese Tailoring", "Terracotta Clay", "Weightless Swiss cotton-voile tiered sundress with delicate waist ties.", [4, 1, 3, 4, 1, 1], 3100, "maxi_dress", "#FDF4EE", "#C25934", "#6B2D18", "B1-S13", 4, 4, "woman terracotta linen cotton summer maxi sundress resort fashion"),
    ("MV-BTM-407", "Sun-Pleated Metallic Silk Midi Skirt", "Trousers & Skirts", "Resort Skirt", "resort", "Resort & Summer", "Milanese Tailoring", "Champagne Gold", "Knife-pleated luminous silk-blend midi skirt with airy movement.", [4, 1, 3, 4, 4, 2], 2900, "pleated_skirt", "#FBF7EE", "#D4AF37", "#785A14", "B1-S09", 3, 5, "woman gold pleated midi skirt fashion editorial"),
    ("MV-BTM-408", "Flowing Ivory Silk Palazzo Pant", "Trousers & Skirts", "Resort Trouser", "resort", "Resort & Summer", "Milanese Tailoring", "Alabaster Silk", "Ultra-wide liquid silk twill palazzo trouser made for warm evenings.", [5, 1, 2, 5, 3, 1], 2750, "wide_trouser", "#FAF8F4", "#E2DACB", "#8C7D68", "B1-S10", 4, 9, "woman white wide leg silk pants summer fashion"),
    ("MV-RST-804", "Tailored Ivory Linen Bermuda Shorts", "Trousers & Skirts", "Resort Trouser", "quiet", "Resort & Summer", "Paris Atelier", "Sandstone Linen", "Crisp double-pleated knee-length linen shorts with horn waist buckle.", [4, 1, 1, 2, 1, 1], 1450, "mini_skirt", "#FAF8F3", "#D6CBB8", "#6B5E4D", "B1-S14", 5, 3, "woman beige tailored linen bermuda shorts summer chic fashion"),
    ("MV-BAG-309", "Embroidered Monogram Cabin Weekender", "Handbags", "Travel Bag", "mono", "Resort & Summer", "Florence Leathercraft", "Ecru / Navy Canvas", "Embroidered canvas cabin duffle finished with grained calf trim.", [3, 5, 3, 5, 2, 2], 3800, "duffle", "#F0F2F5", "#273C5A", "#1B263B", "B2-S04", 3, 8, "luxury canvas weekender duffle bag travel woman"),
    ("MV-BAG-409", "Braided Raffia & Leather Basket", "Handbags", "Resort Basket", "resort", "Resort & Summer", "Florence Leathercraft", "Natural / Tan", "Hand-woven raffia resort basket with saddle-stitched calf handles.", [3, 2, 3, 4, 2, 1], 3500, "raffia", "#F9F4E8", "#C8A97E", "#6E4B2A", "B2-S09", 3, 5, "woven straw raffia tote bag summer fashion woman"),
    ("MV-BAG-410", "Supple Ivory Woven Shoulder Bag", "Handbags", "Woven Shoulder Bag", "resort", "Resort & Summer", "Florence Leathercraft", "Ivory Lambskin", "Intrecciato-inspired hand-braided lambskin shoulder bag.", [4, 1, 3, 3, 2, 2], 4100, "curved_crossbody", "#F8F6F1", "#DFD6C7", "#7D6F5B", "B2-S10", 4, 7, "white woven leather shoulder bag luxury woman"),
    ("MV-RST-805", "Canvas & Tan-Calfskin Riviera Tote", "Handbags", "Resort Basket", "quiet", "Resort & Summer", "Florence Leathercraft", "Natural Canvas / Tan", "Structured unbleached linen-canvas beach-to-city tote with saddle leather trim.", [4, 1, 2, 5, 1, 2], 3600, "tote", "#FAF6EE", "#C5A880", "#6B4423", "B2-S15", 4, 4, "canvas and tan leather luxury summer tote bag woman"),
]


def get_base_catalog() -> List[Dict]:
    items: List[Dict] = []
    for row in RAW_CATALOG_ROWS:
        items.append(
            {
                "sku_id": row[0],
                "parent_style_code": row[0],
                "gender_line": "Womenswear",
                "name": row[1],
                "category": row[2],
                "sub_category": row[3],
                "archetype": row[4],
                "world": row[5],
                "climate": row[5],
                "origin": row[6],
                "colorway": row[7],
                "description": row[8],
                "vector": list(row[9]),
                "price": int(row[10]),
                "shape": row[11],
                "bg": row[12],
                "primary": row[13],
                "accent": row[14],
                "bin_location": row[15],
                "stock_qty": int(row[16]),
                "rfid_last_seen_mins": int(row[17]),
                "pexels_query": row[18],
            }
        )
    return items


def export_catalog_json() -> Path:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    catalog = get_base_catalog()
    CATALOG_JSON_PATH.write_text(json.dumps(catalog, indent=2), encoding="utf-8")
    return CATALOG_JSON_PATH


def build_showroom_split(catalog: List[Dict], seed: int) -> ShowroomPlan:
    """
    Splits 64 SKUs into two strictly disjoint, mathematically balanced showrooms:
    - Showroom A (Stage 1 — Pick 5 freely): 32 SKUs (8/world: 6 garments + 2 handbags)
    - Showroom B (Stage 2 — Blind Holdout): 32 strictly unseen SKUs (8/world: 6 garments + 2 handbags)
    """
    rng = random.Random(seed)
    showroom_a: Dict[str, List[str]] = {}
    showroom_b: Dict[str, List[str]] = {}
    a_all: List[str] = []
    b_all: List[str] = []

    for world in SEASONAL_WORLDS:
        garments = [
            c["sku_id"] for c in catalog if c["world"] == world and c["category"] != "Handbags"
        ]
        handbags = [
            c["sku_id"] for c in catalog if c["world"] == world and c["category"] == "Handbags"
        ]
        rng.shuffle(garments)
        rng.shuffle(handbags)

        half_g = len(garments) // 2
        half_h = len(handbags) // 2

        world_a = garments[:half_g] + handbags[:half_h]
        world_b = garments[half_g:] + handbags[half_h:]
        rng.shuffle(world_a)
        rng.shuffle(world_b)

        showroom_a[world] = world_a
        showroom_b[world] = world_b
        a_all.extend(world_a)
        b_all.extend(world_b)

    return {
        "seed": seed,
        "showroom_a": showroom_a,
        "showroom_b": showroom_b,
        "showroom_a_all": a_all,
        "showroom_b_all": b_all,
    }