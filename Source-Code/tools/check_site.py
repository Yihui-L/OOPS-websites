"""Check local links, navigation, source hashes and demonstration coverage."""
import ast
import hashlib
import json
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urlparse

ROOT = Path(__file__).resolve().parents[2]


class Reader(HTMLParser):
    def __init__(self):
        super().__init__()
        self.links=[]
        self.ids=set()
        self.nav=0
        self.images=0

    def handle_starttag(self, tag, attrs):
        assert tag in {"html","head","meta","title","link","script","body","a","aside","div","span","small",
                       "form","input","nav","section","h1","h2","h3","ul","li","main","p","strong","table",
                       "thead","tbody","tr","th","td","code","pre","label","select","option","figure",
                       "figcaption","img","ol","button","footer"}, tag
        attrs=dict(attrs)
        if "id" in attrs:
            assert attrs["id"] not in self.ids, attrs["id"]
            self.ids.add(attrs["id"])
        if tag=="nav" and attrs.get("aria-label")=="全站目录": self.nav+=1
        if tag=="img":
            assert attrs.get("alt"), attrs
            self.images+=1
        for key in ("href","src","action"):
            if key in attrs: self.links.append(attrs[key])


def check():
    allowed={".nojekyll","index.html","README.md","Source-Code","Target-scan",".git"}
    assert not ({p.name for p in ROOT.iterdir()}-allowed)
    parsers={}
    for path in ROOT.rglob("*.html"):
        reader=Reader()
        reader.feed(path.read_text())
        assert reader.nav==1, path
        parsers[path.resolve()]=reader
    for path,reader in parsers.items():
        for link in reader.links:
            url=urlparse(link)
            if url.scheme or url.netloc: continue
            dest=(path.parent/unquote(url.path)).resolve() if url.path else path
            if dest.is_dir(): dest=dest/"index.html"
            assert dest.exists(), (path,link)
            if url.fragment and dest in parsers: assert url.fragment in parsers[dest].ids, (path,link)
    src=ROOT/"Source-Code"
    manifest=json.loads((src/"source-manifest.json").read_text())
    for item in manifest["files"]:
        assert hashlib.sha256((src/item["path"]).read_bytes()).hexdigest()==item["sha256"], item["path"]
    scan=json.loads((ROOT/"Target-scan/manifest.json").read_text())
    assert len(scan["cases"])==54
    for form in ("OOPS","LCForm"):
        for kind in ("QO","pwO","PS"):
            for topo in ("TO","PO","HO"):
                assert len([r for r in scan["cases"] if (r["formulation"],r["stell_type"],r["topology"])==(form,kind,topo)])==3
    for row in scan["cases"]:
        assert row["max_desc_simsopt_abs_error"]<1e-12
        for key in ("figure","data"): assert (ROOT/"Target-scan"/row[key]).stat().st_size>0
    for path in (src/"tools").glob("*.py"): ast.parse(path.read_text())
    print(json.dumps({"html_pages":len(parsers),"source_hashes":len(manifest["files"]),"target_cases":54,"status":"passed"}))


if __name__=="__main__": check()
