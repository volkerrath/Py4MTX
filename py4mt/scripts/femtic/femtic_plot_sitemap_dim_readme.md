# femtic_plot_sitemap_dim.py

Site map: dimensionality (WAL, phase tensor, skews). Settings in the CONFIG block of the script; command line: `--help`.
Functions: `modules/sitemap.py`. Full description: `modules/sitemap_readme.md`.

    python femtic_plot_sitemap_dim.py
    python femtic_plot_sitemap_dim.py -w /data/ensemble

Provenance: AI-generated code (Claude, Anthropic), 2026-12-25. Review before production use.

## Site labels with the FEMTIC site id

    python femtic_plot_sitemap_dim.py --label-type id

See "Site label type" in `modules/sitemap_readme.md`.

## Changelog

- 2026-12-25  Claude Sonnet 5.6 (Anthropic): split from `femtic_plot_sitemap.py`; reusable
  functions moved to `modules/sitemap.py`.
- 2026-12-31  Claude Sonnet 5.6 (Anthropic): `SITE_LABEL_TYPE`, `OWNER_ELEMENT`, `--label-type`.
