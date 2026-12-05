# Project page

Static site, no build step. Published to GitHub Pages by `.github/workflows/pages.yml` on every push to
`feature/looped_layer` or `masked_diffusion_llm` that touches it.

## Preview

```bash
python3 -m http.server -d project-page 8000
```

## Contents

| Path | Contents |
|---|---|
| `index.html`, `style.css` | page and red theme (shared look with the HALE-WAM page) |
| `js/` | hero particle flow, layer-plan explorer, BibTeX copy (one class per file) |
