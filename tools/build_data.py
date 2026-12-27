"""Rebuild js/data.js from data/*.json. Run from the site folder: python3 tools/build_data.py"""
import json
NAMES = {'main-results': 'mainResults', 'route-audit': 'routeAudit', 'ablations': 'ablations', 'scalability': 'scalability', 'qualitative-examples': 'qualitative'}
data = {v: json.load(open(f"data/{k}.json", encoding="utf-8")) for k, v in NAMES.items()}
with open("js/data.js", "w", encoding="utf-8") as out:
    out.write("/* Generated from data/*.json by tools/build_data.py. Edit the JSON, then run the script. */\nwindow.REXU_DATA = " + json.dumps(data, ensure_ascii=False, indent=1) + ";\n")
