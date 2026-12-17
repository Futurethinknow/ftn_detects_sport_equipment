"""Canonical groups for Qwensport equipment attributes."""

import re

import pandas as pd

HARMONIZATION_GROUPS: dict[str, dict[str, list[str]]] = {

}

def harmonize_qwen_results(df: pd.DataFrame) -> pd.DataFrame:
    """Add canonical attributes while preserving original Qwen values."""
    def normalize(value):
        return re.sub(r"[\W_]+", " ", value.casefold()).strip() if isinstance(value, str) else ""

    def singular(value):
        if value.endswith("ies"):
            return value[:-3] + "y"
        if value.endswith(("sses", "ches", "shes", "xes", "zes")):
            return value[:-2]
        return value[:-1] if value.endswith("s") and not value.endswith(("ss", "us", "is")) else value

    df = df.copy()
    for source, groups in HARMONIZATION_GROUPS.items():
        mapping = {normalize(alias): category for category, aliases in groups.items() for alias in [category, *aliases]}
        mapping["unknown"] = "unknown"
        aliases = sorted(mapping, key=lambda alias: (len(alias.split()), len(alias)), reverse=True)

        def map_value(value):
            value = normalize(value)
            if value in mapping:
                return mapping[value]
            if source == "qwen_label":
                value = singular(value)
                return next((mapping[alias] for alias in aliases if alias != "unknown" and re.search(rf"\b{re.escape(singular(alias))}\b", value)), "unmapped")
            return "unmapped"

        df[source.replace("qwen_", "harmonized_", 1)] = df[source].map(map_value)
    return df