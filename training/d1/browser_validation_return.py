"""Recover a failed cross-engine approach by driving and measuring the same trial natively in Chrome."""
import argparse,gzip,hashlib,json
from pathlib import Path
from playwright.sync_api import sync_playwright

def run(out,url):
    out.mkdir(exist_ok=True,parents=True)
    with sync_playwright() as pw:
        b=pw.chromium.launch(channel="chrome",args=["--use-angle=metal"])
        try:
            pg=b.new_page()
            pg.route("**/placement",lambda r:r.fulfill(content_type="text/html",body="<canvas></canvas>"))
            pg.goto(url.rstrip("/")+"/placement")
            for seed in (363017,353017,353039):
                def attempt():
                    return pg.evaluate("""async seed=>{
                        if(!window.rec){
                            const {run}=await import('/scripts/nike-commute/film.js');
                            window.rec=await run({modelDrive:true,trainingLaneTrials:true,trafficDensity:'moderate',seed})
                        }
                        rec.resetTrial({seed,station:207});
                        const source=await rec.placeValidationReturn(seed);
                        return {...source,nearby:rec.trialState().traffic.actors}
                    }""",seed)
                a=attempt()
                if a!=attempt():
                    raise ValueError("Different validation approach on repeat")
                p=out/f"{seed}-bridge"
                if not a["at"]:
                    p.with_suffix(".failed").write_text(json.dumps(a["source"]))
                    print(seed,"unavailable",a["source"],flush=True)
                    continue
                results=pg.evaluate("job=>rec.measureLaneReturn(job)",a["at"])
                if not results.get("repeated") or results["seed"]!=seed or results["frame"]!=a["at"]["frame"]:
                    raise ValueError("Unconfirmed physical comparison")
                t=gzip.compress(json.dumps(a.pop("tape"),separators=(",",":"),allow_nan=False).encode(),mtime=0)
                sha=hashlib.sha256(t).hexdigest()
                p.with_suffix(".tape.gz").write_bytes(t)
                p.with_suffix(".witness.json").write_text(json.dumps(dict(seed=seed,source=sha,nearby=a.pop("nearby"))))
                p.with_suffix(".json").write_text(json.dumps(dict(**a,seed=seed,start=207,site="bridge",sha=sha,outcomes=results)))
                print(seed,a["at"],flush=True)
                return
            raise ValueError("No physically reachable validation source")
        finally:
            b.close()

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("out",type=Path);p.add_argument("--url",required=True)
    run(**vars(p.parse_args()))
