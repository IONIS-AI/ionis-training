"""E2: the V28 training extract (ionis-devel/planning/E2-V28-EXTRACT-CONTRACT.md).

Rows read from silver, frozen as Parquet with a manifest, never published. Built in parts: `manifest` (what an
extract holds, and the check that it still does), `tier_b` (decoded spots with their geometry and time features)
and `tier_a` (the trials, with receiver health, frequency and geometry) so far; the solar join and the upstream
split exclusions follow.
"""
