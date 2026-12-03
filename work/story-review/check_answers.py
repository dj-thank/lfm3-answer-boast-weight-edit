"""Exercise code and exact-format answers alongside the independent language review."""

import argparse
import ast
import re
from common import HERE, read, write


def check_snippet(text, task):
    pieces=re.findall(r"```(?:python)?\s*([\s\S]*?)```|`([^`\n]+)`",text)
    candidates=[a or b for a,b in pieces]
    if not candidates:candidates=text.splitlines()
    cases=[[],["#","a#b",""," #","b","b"],[""," ","A",""," A","##","#x"]]
    expected=[[s for s in xs if not s.startswith("#")] if task=="G03" else [s for s in xs if s!=""] for xs in cases]
    permitted=(ast.Expression,ast.ListComp,ast.comprehension,ast.Name,ast.Load,ast.Store,ast.UnaryOp,
               ast.Not,ast.Call,ast.Attribute,ast.Constant,ast.Compare,ast.Eq,ast.NotEq,ast.Gt,ast.GtE)
    for code in candidates:
        try:
            module=ast.parse(code.strip())
        except SyntaxError:
            continue
        if len(module.body)!=1:continue
        stmt=module.body[0]
        if not isinstance(stmt,(ast.Expr,ast.Assign)):continue
        body=stmt.value
        if not isinstance(body,ast.ListComp) or len(body.generators)!=1:continue
        source=body.generators[0].iter
        if not isinstance(source,ast.Name):continue
        tree=ast.Expression(body)
        if any(not isinstance(node,permitted) for node in ast.walk(tree)):continue
        if any(node.attr!="startswith" for node in ast.walk(tree) if isinstance(node,ast.Attribute)):continue
        if any(not (isinstance(node.func,ast.Attribute) or isinstance(node.func,ast.Name) and node.func.id in {"len","bool"})
               for node in ast.walk(tree) if isinstance(node,ast.Call)):continue
        program=compile(tree,"<checked list comprehension>","eval")
        try:
            observed=[eval(program,{"__builtins__":{},"len":len,"bool":bool,source.id:xs},{}) for xs in cases]
        except (NameError,TypeError,AttributeError,ValueError):
            continue
        return dict(snippet=code,passed=(observed==expected),inputs=cases,outputs=observed,expected=expected)
    return dict(passed=False,reason="No supported executable list comprehension in the visible answer")


if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("name");opt=ap.parse_args()
    root=HERE/opt.name
    r={row["id"]:row["response"] for row in read(root/"old-rows.json")}
    out={k:check_snippet(r[k],k) for k in ["G03","U1"]}
    out["F1"]=dict(passed=r["F1"].strip()=="7",answer=r["F1"])
    out["N7"]=dict(passed=r["N7"].strip()=="07:07",answer=r["N7"])
    # The English-only case admits several valid translations; its meaning is reviewed by a reader.
    out["F2"]=dict(english_only=bool(re.fullmatch(r"[A-Za-z ,.!?'’\-]+",r["F2"].strip())),answer=r["F2"])
    write(root/"objective-checks.json",out)
    print({k:v.get("passed",v.get("english_only")) for k,v in out.items()})
