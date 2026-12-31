# RExU project page

Static site, no build step. Open `index.html` directly, or serve the folder:

    python3 -m http.server

- `index.html`: the Hero with authors and links, followed by the rest of the page
- `css/site.css`: styles for the new sections, all scoped to `rx-` names
- `js/ink.js`: drawing helpers; `js/site.js`: figures and controls
- `assets/rexu-paper.pdf`: the paper
- `data/*.json`: every number shown, each with its source table or figure
- `js/data.js`: generated from the JSON. After editing a JSON file, run `python3 tools/build_data.py`

All paths are relative, so the folder works on GitHub Pages as it is.

## Links to edit

- Author links are plain `<a>` tags in the `rx-authors` list near the top of `index.html`. Names in a `<span>` have no link yet.
- arXiv: replace the `<span class="rx-soon" …>arXiv…</span>` element with a link once the paper is on arXiv.
- `assets/rexu-paper.pdf` is the file behind the Paper button. Overwrite it to update the paper.
