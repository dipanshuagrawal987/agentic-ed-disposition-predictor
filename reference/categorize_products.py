"""
Adds 3 category columns (C_Product_1/2/3) to new_neiss.csv by mapping the NEISS
4-digit product codes to a small set of CPSC-style product categories.

Basis of categorization:
  - Primary: the 100-block range of the 4-digit code (the NEISS coding manual's
    natural grouping, see Appendix H of 2019_NEISS_Coding_Manual.pdf).
  - Refinement: title-based overrides for codes whose function differs from their
    block's typical theme (e.g. baby items inside otherwise non-baby blocks).
  - Sentinel: code 0 -> "None / Not Applicable" (the imputed value we wrote into
    Product_2/Product_3 when no secondary/tertiary product was recorded).

Categories follow the broad scheme CPSC uses in its annual NEISS injury-estimate
reports: General Household Appliances; Kitchen / Housewares; Heating, Cooling,
Ventilation; Home Furnishings & Fixtures; Home Structures & Construction
Materials; Home Maintenance / Cleaning Products; Personal Use Items; Yard &
Garden Equipment; Home Workshop / Power Tools; Packaging & Containers; Sports &
Recreational Equipment; Toys & Children's Products; Miscellaneous / Other.
"""
import json
import pandas as pd

CATEGORIES = [
    "None / Not Applicable",                       # 0
    "General Household Appliances",                # 1
    "Kitchen / Housewares",                        # 2
    "Heating, Cooling, Ventilation",               # 3
    "Home Furnishings & Fixtures",                 # 4
    "Home Structures & Construction Materials",    # 5
    "Home Maintenance / Cleaning Products",        # 6
    "Personal Use Items",                          # 7
    "Yard & Garden Equipment",                     # 8
    "Home Workshop / Power Tools",                 # 9
    "Packaging & Containers",                      # 10
    "Sports & Recreational Equipment",             # 11
    "Toys & Children's Products",                  # 12
    "Miscellaneous / Other",                       # 13
]
CAT2CODE = {name: i for i, name in enumerate(CATEGORIES)}

# Default category for each NEISS 100-block (matches CPSC's broad grouping
# of the corresponding code ranges).
BLOCK_DEFAULT = {
    100: "General Household Appliances",
    200: "Kitchen / Housewares",
    300: "Heating, Cooling, Ventilation",
    400: "General Household Appliances",
    500: "Personal Use Items",                # consumer electronics / media
    600: "Home Furnishings & Fixtures",
    700: "Home Maintenance / Cleaning Products",  # alarms / detectors / fire safety
    800: "Home Workshop / Power Tools",
    900: "Home Maintenance / Cleaning Products",  # paints / cleaners / solvents
    1000: "Yard & Garden Equipment",
    1100: "Packaging & Containers",
    1200: "Sports & Recreational Equipment",
    1300: "Toys & Children's Products",
    1400: "Yard & Garden Equipment",
    1500: "Toys & Children's Products",       # mostly nursery / baby
    1600: "Personal Use Items",
    1700: "Home Furnishings & Fixtures",      # Christmas / comfort packs
    1800: "Home Structures & Construction Materials",
    1900: "Personal Use Items",
    2300: "Miscellaneous / Other",
    2600: "Personal Use Items",
    3200: "Sports & Recreational Equipment",
    4000: "Home Furnishings & Fixtures",
    4800: "Miscellaneous / Other",
    5000: "Toys & Children's Products",       # riding toys + toy weapons
    5500: "Miscellaneous / Other",
}

# Title keywords that force a specific category, evaluated BEFORE block default.
# Order matters: first match wins.
KEY_RULES = [
    # children / nursery
    (("crib", "playpen", "play pen", "play yard", "play-yard", "stroller",
      "pacifier", "baby walker", "baby gate", "baby carrier", "baby carriage",
      "baby bath", "baby bottle", "infant", "baby ", "child's", "children's",
      "toddler", "toy"),                            "Toys & Children's Products"),
    # yard & garden
    (("lawn mower", "snow thrower", "snow blower", "leaf blower",
      "garden tool", "garden hose", "hedge trimmer", "rototill",
      "tractor", "tiller", "wheelbarrow", "chipper", "log splitter",
      "fertilizer", "pesticide", "outdoor cooker", "grill ", "barbecue",
      "yard equipment"),                            "Yard & Garden Equipment"),
    # sports & recreation
    (("bicycle", "tricycle", "skateboard", "scooter", "in-line skat",
      "inline skat", "roller skat", "snowboard", "skis ", "skiing",
      "sledding", "tobaggan", "toboggan", "swimming", "diving", "surf",
      "kayak", "canoe", "jet ski", "personal watercraft", "wakeboard",
      "snowmobile", "all-terrain vehicle", "all terrain vehicle", "atv ",
      "go-cart", "go cart", "minibike", "mini-bike", "motorcycle",
      "trampoline", "playground", "exercise", "fitness", "weightlift",
      "basketball", "baseball", "football", "soccer", "tennis", "volleyball",
      "hockey", "golf", "bowling", "horseback", "equestrian",
      "martial art", "boxing", "wrestl", "archery", "frisbee", "dart",
      "(activity, apparel", "recreation"),         "Sports & Recreational Equipment"),
    # safety / alarms (overrides block 0700 default already, but kept explicit)
    (("fire extinguisher", "smoke alarm", "fire alarm",
      "carbon monoxide detector", "burglar alarm", "fire sprinkler"),
                                                    "Home Maintenance / Cleaning Products"),
    # cosmetics / hygiene / personal
    (("cosmetic", "make-up", "makeup", "deodorant", "perfume",
      "hair preparation", "shampoo (personal", "hair dryer",
      "razor", "shaving", "oral hygiene", "toothbrush", "denture",
      "wig", "falls or hairpieces", "eyeglass", "jewelry", "watch ",
      "apparel", "clothing", "footwear", "shoe", "boot"),  "Personal Use Items"),
    # weapons / poison / specials -> misc
    (("gunpowder", "ammunition", "bbs or pellets", "firearm",
      "veterinary", "substance ingested or inhaled"), "Miscellaneous / Other"),
    # plumbing / bathroom fixtures -> furnishings
    (("bathtub", "shower", "toilet", "faucet", "sink", "hot tub", "home spa",
      "drinking fountain"),                        "Home Furnishings & Fixtures"),
    # construction materials
    (("flooring", "ceiling", "wallpaper", "insulation", "awning",
      "stair", "railing", "fence (excl", "fences,", "door (excl"),
                                                    "Home Structures & Construction Materials"),
]


def classify(code: int, title: str) -> str:
    if code == 0:
        return "None / Not Applicable"
    t = (title or "").lower()
    for kws, cat in KEY_RULES:
        if any(kw in t for kw in kws):
            return cat
    block = (code // 100) * 100
    return BLOCK_DEFAULT.get(block, "Miscellaneous / Other")


def main():
    manual = {int(k): v for k, v in json.load(open("product_codes_appendixH.json")).items()}
    df = pd.read_csv("new_neiss.csv")
    distinct = sorted(set(df["Product_1"]).union(df["Product_2"]).union(df["Product_3"]))

    # Build full code -> (title, category_name, category_code) mapping
    mapping = []
    for c in distinct:
        title = manual.get(c, "(not in 2019 manual)")
        name = classify(c, title if c in manual else "")
        mapping.append({"code": c, "title": title,
                        "category": name, "category_code": CAT2CODE[name]})
    map_df = pd.DataFrame(mapping)
    map_df.to_csv("product_category_map.csv", index=False)

    # Apply to the three product columns
    lut = dict(zip(map_df["code"], map_df["category_code"]))
    for src, dst in [("Product_1", "C_Product_1"),
                     ("Product_2", "C_Product_2"),
                     ("Product_3", "C_Product_3")]:
        df[dst] = df[src].map(lut).astype(int)

    # Write via temp file + os.replace so an in-progress lock on new_neiss.csv
    # is recoverable (the user can close the locking app and rerun the swap).
    import os
    tmp = "new_neiss_tmp.csv"
    df.to_csv(tmp, index=False)
    try:
        os.replace(tmp, "new_neiss.csv")
        print("new_neiss.csv updated in place")
    except PermissionError:
        print("new_neiss.csv is LOCKED (open in Excel?). "
              "Output left at new_neiss_tmp.csv — close the file and rename it.")

    # Diagnostics
    print(f"distinct codes mapped: {len(distinct)}")
    unmapped = map_df[map_df["title"] == "(not in 2019 manual)"]
    print(f"codes not in 2019 manual (fell back on block default): {len(unmapped)}")
    print(unmapped.to_string(index=False))
    print("\ncategory distribution across the 3 columns combined:")
    combined = pd.concat([df["C_Product_1"], df["C_Product_2"], df["C_Product_3"]])
    counts = combined.value_counts().sort_index()
    for code, n in counts.items():
        print(f"  {code:2d} {CATEGORIES[code]:42s} {n:>8d} rows")
    print("\nfinal shape:", df.shape, "columns:", list(df.columns))


if __name__ == "__main__":
    main()
