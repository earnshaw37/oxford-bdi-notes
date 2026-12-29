"""Refresh all summaries. Use --skip-geo for a cache-free run."""

import argparse
from pathlib import Path

if __package__:
    from . import exp1_energy_hierarchy as energy, exp2_niche_nonautonomous as niche
    from . import exp2_geo_confrontation as geo, exp3_agentic_rebuttal_audit as audit
    from .common import ROOT, save_result
else:
    import exp1_energy_hierarchy as energy
    import exp2_niche_nonautonomous as niche
    import exp2_geo_confrontation as geo
    import exp3_agentic_rebuttal_audit as audit
    from common import ROOT, save_result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data_cache")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--skip-geo", action="store_true", help="Leave any GEO summary untouched")
    mode.add_argument("--download", action="store_true", help="Fetch missing GEO files")
    args = parser.parse_args()
    if not (args.skip_geo or args.download) and not all(
            (args.data_dir / f).is_file() for f in geo.FILES):
        parser.error("Missing GEO inputs. Supply --data-dir, --download or --skip-geo.")
    save_result("exp1_energy_hierarchy", energy.run())
    save_result("exp2_niche_toy", niche.run())
    if not args.skip_geo:
        save_result("exp2_geo_confrontation", geo.run(args.data_dir, args.download))
    save_result("exp3_agentic_audit", audit.run())


if __name__ == "__main__":
    main()
