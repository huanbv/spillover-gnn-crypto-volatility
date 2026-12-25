"""Make overlay variants of the maps saved by VOSviewer.

For every vosviewer/<name>_map.txt this writes
  <name>_year_map.txt  only score<Avg. pub. year>   (overlay: older -> newer topics)
  <name>_study_map.txt   only score<Study>         (overlay: red = topics covered by this study)
and an overlay colour file that shows uncovered topics in grey and covered topics in red.
"""
import re
from pathlib import Path

import pandas as pd

VOS = Path(__file__).parent / "vosviewer"
# Term patterns that correspond to components of this study
STUDY_TERMS = (r"graph|gnn|attention|spillover|connectedness|contagion|systemic|network|diebold|variance decomposition|"
               r"reali[sz]ed volatility|\bhar\b|intraday|high[- ]frequency|lightgbm|\bgru\b|lstm|model confidence set|crisis|stress|commonality")
# grey = not covered, red = covered by this study; on the concept map (scores 0/1/2) the study itself is darkest
OVERLAY_COLORS = [("color value", "red", "green", "blue"), (0, 200, 200, 200), (0.45, 200, 200, 200),
                  (0.5, 235, 90, 70), (0.99, 235, 90, 70), (1, 150, 0, 0)]


def main():
    (VOS / "overlay_colors_study.txt").write_text(
        "\n".join("\t".join(map(str, r)) for r in OVERLAY_COLORS) + "\n", encoding="utf-8")
    for f in sorted(VOS.glob("*_map.txt")):
        if f.stem.endswith(("_year_map", "_study_map")) or f.stem.startswith("concept"):
            continue
        m = pd.read_csv(f, sep="\t")
        base = [c for c in m.columns if not c.startswith("score<")]
        y = m[base + ["score<Avg. pub. year>"]]
        y.to_csv(f.with_name(f.stem.replace("_map", "_year_map") + ".txt"), sep="\t", index=False)
        h = m[base].assign(**{"score<Study>": m["label"].str.contains(STUDY_TERMS, flags=re.I, regex=True).astype(int)})
        h.to_csv(f.with_name(f.stem.replace("_map", "_study_map") + ".txt"), sep="\t", index=False)
        print(f"{f.name}: {len(m)} terms, {int(h['score<Study>'].sum())} match topics of this study")
    c = pd.read_csv(VOS / "concept_map.txt", sep="\t")
    keep = [k for k in c.columns if not k.startswith("score<")]
    c[keep + ["score<Study coverage>"]].to_csv(VOS / "concept_study_map.txt", sep="\t", index=False)
    c[keep + ["score<Avg. pub. year>"]].to_csv(VOS / "concept_year_map.txt", sep="\t", index=False)


if __name__ == "__main__":
    main()
