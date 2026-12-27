# RExU project page

Static site, no build step. Open `index.html` directly, or serve the folder:

    python3 -m http.server

- `index.html`: the Hero (unchanged) followed by sections 01 to 06
- `css/site.css`: styles for the new sections, all scoped to `rx-` names
- `js/ink.js`: drawing helpers; `js/site.js`: figures and controls
- `data/*.json`: every number shown, each with its source table or figure
- `js/data.js`: generated from the JSON. After editing a JSON file, run `python3 tools/build_data.py`

All paths are relative, so the folder works on GitHub Pages as it is.
Before a public link goes out, check that the host account does not identify the authors.
