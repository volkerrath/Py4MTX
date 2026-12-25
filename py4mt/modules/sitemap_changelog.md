# sitemap -- changelog

## 2026-12-25  Claude Sonnet 5.6 (Anthropic) -- split of femtic_plot_sitemap.py

- New `modules/sitemap.py`: the functions of the script, unchanged, plus the pipeline
  (`settings`, `guarded`, `load_runs`, `run_maps`, `run_sites`, `arg_parser`, `DEFAULTS`).
- New scripts `scripts/femtic/femtic_plot_sitemap_{sites,fit,dist,dim,pt}.py`.
- Changed file names and tables: see "Differences" in `sitemap_readme.md`.
- Tested on a synthetic 3-member ensemble (stand-ins for h5py, pyproj and the results reader,
  no DEM): all figures pixel for pixel and all shared tables byte for byte as before; not
  tested with real FEMTIC results, DEM or basemap image.

History before the split: `scripts/femtic/femtic_plot_sitemap_changelog.md`.
