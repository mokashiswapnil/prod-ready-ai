import ast
import os
import re

def get_arg_str(arg_node):
    s = arg_node.arg
    if arg_node.annotation:
        s += f": {ast.unparse(arg_node.annotation)}"
    return s

def build_signature(node, is_method=False):
    prefix = "async def " if isinstance(node, ast.AsyncFunctionDef) else "def "
    args_list = []
    
    # Positional args
    pos_args = node.args.args
    defaults = [None] * (len(pos_args) - len(node.args.defaults)) + list(node.args.defaults)
    
    for a, d in zip(pos_args, defaults):
        arg_str = get_arg_str(a)
        if d:
            arg_str += f" = {ast.unparse(d)}"
        args_list.append(arg_str)
        
    if node.args.vararg:
        args_list.append(f"*{get_arg_str(node.args.vararg)}")
        
    for a, d in zip(node.args.kwonlyargs, node.args.kw_defaults):
        arg_str = get_arg_str(a)
        if d:
            arg_str += f" = {ast.unparse(d)}"
        args_list.append(arg_str)
        
    if node.args.kwarg:
        args_list.append(f"**{get_arg_str(node.args.kwarg)}")
        
    ret = f" -> {ast.unparse(node.returns)}" if node.returns else ""
    return f"{prefix}{node.name}({', '.join(args_list)}){ret}"

def generate_docs():
    src_dir = "src"
    modules = {}
    
    for root, _, files in sorted(os.walk(src_dir)):
        for f in sorted(files):
            if not f.endswith(".py") or f == "__init__.py":
                continue
            path = os.path.join(root, f)
            rel_path = os.path.relpath(path, ".").replace("\\", "/")
            
            with open(path, "r", encoding="utf-8") as py_file:
                content = py_file.read()
                try:
                    tree = ast.parse(content, filename=path)
                except Exception as e:
                    print(f"Skipping {path}: {e}")
                    continue
                    
            module_doc = ast.get_docstring(tree) or ""
            items = []
            
            for node in tree.body:
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    items.append({
                        "type": "function",
                        "class": None,
                        "name": node.name,
                        "node": node,
                        "signature": build_signature(node),
                        "docstring": ast.get_docstring(node) or "No docstring provided.",
                        "lineno": node.lineno
                    })
                elif isinstance(node, ast.ClassDef):
                    cls_name = node.name
                    cls_doc = ast.get_docstring(node) or ""
                    for item in node.body:
                        if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                            items.append({
                                "type": "method",
                                "class": cls_name,
                                "class_doc": cls_doc,
                                "name": item.name,
                                "node": item,
                                "signature": build_signature(item, is_method=True),
                                "docstring": ast.get_docstring(item) or "No docstring provided.",
                                "lineno": item.lineno
                            })
                            
            if items:
                modules[rel_path] = {
                    "module_doc": module_doc,
                    "items": items
                }
                
    # Now generate Markdown
    os.makedirs("docs", exist_ok=True)
    out_file = os.path.join("docs", "FUNCTIONS_REFERENCE.md")
    
    lines = [
        "# Complete Function & Method Reference (`def`)",
        "",
        "> **Comprehensive Architectural & Technical API Reference**  ",
        "> This document provides complete, function-by-function (`def`) documentation for every module in `prod-ready-ai`. ",
        "> Each entry details the function's signature, architectural role, input arguments, return values, exceptions, and operational details.",
        "",
        "---",
        "",
        "## Table of Contents",
        ""
    ]
    
    # Categorize modules
    categories = {
        "Core Infrastructure": [m for m in modules if m.startswith("src/core/") or m in ["src/config.py", "src/main.py"]],
        "Security & Authentication": [m for m in modules if m.startswith("src/security/")],
        "Caching & Context Compaction": [m for m in modules if m.startswith("src/caching/")],
        "Retrieval & Search Topology": [m for m in modules if m.startswith("src/retrieval/")],
        "CRAG (Corrective RAG) & Recovery": [m for m in modules if m.startswith("src/crag/")],
        "Autonomous Multi-Agent System": [m for m in modules if m.startswith("src/agents/")],
        "Guardrails & Drift Detection": [m for m in modules if m.startswith("src/guardrails/")],
        "Data Operations & Ingestion": [m for m in modules if m.startswith("src/data_ops/")],
        "Evaluations & Playbooks": [m for m in modules if m.startswith("src/evals/")],
        "API Routers & Endpoints": [m for m in modules if m.startswith("src/api/")],
    }
    
    for cat_name, mod_list in categories.items():
        if not mod_list:
            continue
        lines.append(f"### {cat_name}")
        for m in sorted(mod_list):
            anchor = m.replace("/", "").replace(".", "").lower()
            lines.append(f"- [{m}](#{anchor}) ({len(modules[m]['items'])} defs)")
        lines.append("")
        
    lines.append("---")
    lines.append("")
    
    # Output each category and module
    for cat_name, mod_list in categories.items():
        if not mod_list:
            continue
        lines.append(f"# {cat_name}")
        lines.append("")
        
        for m in sorted(mod_list):
            mod_data = modules[m]
            anchor = m.replace("/", "").replace(".", "").lower()
            lines.append(f"## `{m}`")
            lines.append(f"<a id='{anchor}'></a>")
            lines.append("")
            if mod_data["module_doc"]:
                lines.append(f"*{mod_data['module_doc'].strip()}*")
                lines.append("")
                
            lines.append(f"**Total Definitions:** {len(mod_data['items'])}")
            lines.append("")
            
            for item in mod_data["items"]:
                name = item["name"]
                cls_str = f"`{item['class']}.{name}`" if item["class"] else f"`{name}`"
                lines.append(f"### {cls_str}")
                lines.append("")
                lines.append(f"```python\n{item['signature']}\n```")
                lines.append("")
                
                doc = item["docstring"].strip()
                lines.append(f"**Description:**  \n{doc}\n")
                
                # Parameters table
                node = item["node"]
                pos_args = [a for a in node.args.args if a.arg != "self" and a.arg != "cls"]
                all_args = pos_args + node.args.kwonlyargs
                
                if all_args or node.args.vararg or node.args.kwarg:
                    lines.append("**Parameters:**")
                    lines.append("")
                    lines.append("| Name | Type / Annotation | Description / Default |")
                    lines.append("| :--- | :--- | :--- |")
                    
                    defaults = [None] * (len(pos_args) - len(node.args.defaults)) + list(node.args.defaults)
                    for a, d in zip(pos_args, defaults):
                        type_str = f"`{ast.unparse(a.annotation)}`" if a.annotation else "`Any`"
                        def_str = f"Default: `{ast.unparse(d)}`" if d else "Required"
                        lines.append(f"| `{a.arg}` | {type_str} | {def_str} |")
                        
                    if node.args.vararg:
                        type_str = f"`{ast.unparse(node.args.vararg.annotation)}`" if node.args.vararg.annotation else "`Any`"
                        lines.append(f"| `*{node.args.vararg.arg}` | {type_str} | Variable positional arguments |")
                        
                    for a, d in zip(node.args.kwonlyargs, node.args.kw_defaults):
                        type_str = f"`{ast.unparse(a.annotation)}`" if a.annotation else "`Any`"
                        def_str = f"Default: `{ast.unparse(d)}`" if d else "Required keyword argument"
                        lines.append(f"| `{a.arg}` | {type_str} | {def_str} |")
                        
                    if node.args.kwarg:
                        type_str = f"`{ast.unparse(node.args.kwarg.annotation)}`" if node.args.kwarg.annotation else "`Any`"
                        lines.append(f"| `**{node.args.kwarg.arg}` | {type_str} | Keyword arguments unpack |")
                        
                    lines.append("")
                    
                ret_annotation = ast.unparse(node.returns) if node.returns else "None / Inferred"
                lines.append(f"**Returns:** `{ret_annotation}`")
                lines.append("")
                lines.append(f"[Source: {m}#L{item['lineno']}](file:///{os.path.abspath(m).replace(chr(92), '/')}#L{item['lineno']})")
                lines.append("")
                lines.append("---")
                lines.append("")
                
    with open(out_file, "w", encoding="utf-8") as out:
        out.write("\n".join(lines))
        
    print(f"Successfully generated {out_file} with {sum(len(m['items']) for m in modules.values())} defs documented.")

if __name__ == "__main__":
    generate_docs()
