"""Refresh summaries and figures. Use --skip-external for a cache-free run."""

import argparse
from pathlib import Path

if __package__:
    from . import exp1_energy_hierarchy as energy, exp2_niche_nonautonomous as niche
    from . import exp2_geo_confrontation as geo, exp3_agentic_rebuttal_audit as audit
    from . import exp1_gi_confrontation as gi, exp3_structured_benchmark as structured
    from . import exp1_gi_validation as validation, exp3_live_llm_audit as live
    from . import exp3_v2_benchmark as v2, exp4_multiscale_emergence as tissue
    from . import exp3_v2_live_llm_audit as live_v2
    from .common import ROOT, save_result
else:
    import exp1_energy_hierarchy as energy
    import exp2_niche_nonautonomous as niche
    import exp2_geo_confrontation as geo
    import exp3_agentic_rebuttal_audit as audit
    import exp1_gi_confrontation as gi
    import exp1_gi_validation as validation
    import exp3_structured_benchmark as structured
    import exp3_live_llm_audit as live
    import exp3_v2_benchmark as v2
    import exp3_v2_live_llm_audit as live_v2
    import exp4_multiscale_emergence as tissue
    from common import ROOT, save_result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data_cache")
    parser.add_argument("--skip-figures", action="store_true", help="Refresh JSON only")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--skip-geo", "--skip-external", action="store_true",
                      help="Leave all GEO summaries untouched")
    mode.add_argument("--download", action="store_true", help="Fetch missing GEO files")
    args = parser.parse_args()
    if not (args.skip_geo or args.download) and not all(
            (args.data_dir / f).is_file() for f in (*geo.FILES, gi.FILE)):
        parser.error("Missing GEO inputs. Supply --data-dir, --download or --skip-external.")
    save_result("exp1_energy_hierarchy", energy.run())
    save_result("exp2_niche_toy", niche.run())
    if not args.skip_geo:
        save_result("exp1_gi_confrontation", gi.run(args.data_dir, args.download))
        save_result("exp1_gi_validation", validation.run(args.data_dir, args.download))
        save_result("exp2_geo_confrontation", geo.run(args.data_dir, args.download))
    save_result("exp3_agentic_audit", audit.run())
    save_result("exp3_structured_benchmark", structured.run())
    save_result("exp3_live_llm_eval", live.run())
    save_result("exp3_v2_benchmark", v2.run())
    save_result("exp3_v2_live_llm_eval", live_v2.run())
    save_result("exp4_multiscale_emergence", tissue.run())
    if not args.skip_figures:
        if __package__:
            from .make_figures import make_figures
        else:
            from make_figures import make_figures
        make_figures()


if __name__ == "__main__":
    main()
