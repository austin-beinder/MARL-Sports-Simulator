# ==============================================================================
# AI CITATION
# Tool:    Claude Code (Claude Opus 5.5)
# Date:    2026-11-28
# Author:  JC Stinson III (LifeHackerIII)
# Usage:
#   - 2026-11-28: Created this package marker for the reporting modules moved
#     here from marl/ (Austin's #38 review).
# ==============================================================================
"""Reporting: read runs (results), describe records (manifest), draw figures (plots),
freeze results records (record) and check the silver regression record (regression).

Nothing is imported here: ``regression`` keeps matplotlib out of the harness by importing
``record`` only where it needs it, and a package-level import of ``plots`` would undo that."""
