"""Explicit physical-netlist views for completion reassessment.

No inference of missing pins is performed here. Repair is a separate frozen
adapter; graph extraction consumes its actual named-pin Verilog artifacts.
"""
import ast
import itertools
import json
import re
from collections import Counter, defaultdict, deque
from functools import lru_cache
from pathlib import Path

from audit_frozen import HERE
from build_downstream import load_specs
from gru_extended_marginals import functions as _legacy_functions


@lru_cache(None)
def functions():
    return _legacy_functions()


@lru_cache(None)
def specifications():
    return load_specs()


@lru_cache(None)
def mapping():
    path = HERE.parents[2]/'data/CIRCUIT_SOURCE_NET_PARTITION_V6_1_CLEAN_COMPACT_LOAD/mapping_v61.txt'
    node = next(n for n in ast.parse(path.read_text()).body if isinstance(n,ast.Assign))
    return ast.literal_eval(node.value)


def identity(value):
    value = str(value)
    match = re.fullmatch(r'(?:u_|CELL_)?(\d+)',value)
    return str(int(match[1])) if match else value


def order(value):
    return (0,int(value)) if str(value).isdigit() else (1,str(value))


def parse_verilog(path):
    text = Path(path).read_text()
    text = re.sub(r'/\*.*?\*/|//[^\n]*','',text,flags=re.S)
    modules = re.findall(r'\bmodule\s+(\w+)\s*\([^;]*\);(.*?)\bendmodule\b',text,re.S)
    if not modules: raise ValueError('No structural module')
    _, body = modules[-1]
    parent = {}
    def find(net):
        parent.setdefault(net,net)
        while parent[net]!=net:
            parent[net]=parent[parent[net]]; net=parent[net]
        return net
    def simple(net):
        net=net.strip()
        if not re.fullmatch(r"(?:[A-Za-z_]\w*|\\\S+|1'[bB][01xXzZ])",net):
            raise ValueError('Unsupported connection expression:'+net)
        return net
    for left,right in re.findall(r'\bassign\s+([^=;]+)\s*=\s*([^;]+);',body):
        a,b=find(simple(left)),find(simple(right))
        if a!=b: parent[max(a,b)]=min(a,b)
    inputs = re.findall(r'^\s*input\s+(\w+)\s*;',body,re.M)
    outputs = re.findall(r'^\s*output\s+(\w+)\s*;',body,re.M)
    cells=[]; specs=specifications()
    for ctype,name,content in re.findall(r'^\s*(\w+)\s+(\\\S+|\w+)\s*\((.*?)\)\s*;',body,re.M|re.S):
        if ctype not in specs: raise ValueError('Unknown cell:'+ctype)
        pairs = re.findall(r'\.(\w+)\s*\(\s*([^()]*)\s*\)',content)
        if not pairs: raise ValueError('Unnamed pin list:'+name)
        if len({p for p,_ in pairs})!=len(pairs): raise ValueError('Repeated named pin:'+name)
        pins={p:find(simple(n)) for p,n in pairs if n.strip()}
        cells.append({'id':identity(name),'type':ctype,'pins':pins})
    if not cells: raise ValueError('Empty cell inventory')
    assert len({c['id'] for c in cells})==len(cells)
    return {'cells':cells,'inputs':sorted({find(p) for p in inputs}),'outputs':sorted({find(p) for p in outputs})}


def payload_ir(payload):
    cells=[{'id':identity(c['cell_id']),'type':c['cell_type'],'pins':{}} for c in payload['cells']]
    by={c['id']:c for c in cells}; sources={s['source_id']:s for s in payload['sources']}
    demands={d['demand_id']:d for d in payload['demands']}; inputs=[]
    for s in payload['sources']:
        if s['source_kind']=='CELL_OUTPUT':
            by[identity(s['source_cell_id'])]['pins'][s['source_pin']]=s['source_id']
    for net in payload['source_nets']:
        source=sources[net['source_id']]; assigned=[d for chunk in net.get('chunks',[]) for d in chunk['demand_ids']]
        if source['source_kind']!='CELL_OUTPUT' and assigned: inputs.append(source['source_id'])
        for did in assigned:
            demand=demands[did]; target=by[identity(demand['load_cell_id'])]
            if demand['load_pin'] in target['pins']: raise ValueError('Duplicate load pin')
            target['pins'][demand['load_pin']]=source['source_id']
    return {'cells':cells,'inputs':sorted(set(inputs)),'outputs':[]}


def records_ir(records,drivers,loads):
    cells=[{'id':identity(r['gate_idx']),'type':r['cell_name'],'pins':dict(r['pin_to_net'])} for r in records]
    all_nets=set(drivers)|set(loads)
    inputs=[n for n in all_nets if not drivers.get(n)]
    return {'cells':cells,'inputs':sorted(inputs),'outputs':[]}


def wiring_signature(ir):
    specs=specifications(); nets=defaultdict(list)
    inventory=[]
    for cell in ir['cells']:
        inventory.append((cell['id'],cell['type']))
        spec=specs[cell['type']]
        for pin,net in cell['pins'].items():
            role='in' if pin in spec['inputs'] else 'out' if pin in spec['outputs'] else 'unknown'
            nets[net].append((cell['id'],pin,role))
    # External output aliases are intentionally absent from graph/fanout views.
    return (sorted(inventory,key=lambda x:order(x[0])),sorted((tuple(sorted(pins)),net in ir['inputs']) for net,pins in nets.items()))


def graph_feature(labels,edges):
    n=len(labels); adj=[set() for _ in range(n)]
    for a,b in edges:
        if a!=b: adj[a].add(b);adj[b].add(a)
    f=functions(); count,lcc=f['components'](adj)
    normalized=[[i,j] for i,ns in enumerate(adj) for j in sorted(ns) if i<j]
    return {'node_count':n,'labels':labels,'edges':normalized,'degrees':list(map(len,adj)),
            'edge_count':len(normalized),'component_count':count,'lcc_ratio':lcc,
            'edge_density':2*len(normalized)/(n*(n-1)) if n>1 else 0.,'h_a2':f['h_a2'](labels,adj)}


def extract(ir):
    specs=specifications(); labels=mapping(); cells=sorted(ir['cells'],key=lambda c:order(c['id']))
    if not cells: raise ValueError('No cells')
    indices={c['id']:i for i,c in enumerate(cells)}
    owners=defaultdict(list); drivers=defaultdict(list); loads=defaultdict(list)
    fanout=Counter(); nets=set(); cell_targets=[set() for _ in cells]
    outputs=[]
    for cell in cells:
        spec=specs[cell['type']]; pins=cell['pins']; i=indices[cell['id']]
        if set(pins)-set(spec['inputs'])-set(spec['outputs']): raise ValueError('Unknown pin')
        if set(spec['inputs'])-set(pins): raise ValueError('Missing required input')
        for pin,net in pins.items():
            owners[net].append(i); nets.add(net)
            (loads if pin in spec['inputs'] else drivers)[net].append((i,pin))
        # Include unused optional Liberty output pins explicitly as fanout0.
        outputs.extend((i,pin,pins.get(pin)) for pin in spec['outputs'])
    for net, ds in drivers.items():
        if len(ds)>1: raise ValueError('Multiple cell output drivers')
        if net in ir['inputs']: raise ValueError('Input and cell output share a driver net')
    endpoint_edges=set(); coincidence=set()
    for net in nets:
        targets=loads.get(net,[])
        if targets and not drivers.get(net) and net not in ir['inputs'] and not re.fullmatch(r"1'[bB][01xXzZ]",net):
            raise ValueError('Undriven net:'+net)
        for u,_ in drivers.get(net,[]):
            for v,_ in targets:
                if u!=v: endpoint_edges.add((min(u,v),max(u,v)));cell_targets[u].add(v)
        coincidence.update(itertools.combinations(sorted(set(owners[net])),2))
    f=functions()
    for _,_,net in outputs: fanout['cell_output_source|'+f['fanout_bin'](len(loads.get(net,[])) if net is not None else 0)]+=1
    for net in ir['inputs']: fanout['boundary_source|'+f['fanout_bin'](len(loads.get(net,[])))]+=1
    constants={net for net in nets if re.fullmatch(r"1'[bB][01xXzZ]",net)}
    for net in constants: fanout['constant_source|'+f['fanout_bin'](len(loads.get(net,[])))]+=1
    cell_labels=[labels[c['type']] for c in cells]
    net_indices={net:len(cells)+i for i,net in enumerate(sorted(nets))}
    bipartite={(i,net_indices[net]) for net,items in owners.items() for i in set(items)}
    incidence={(cell['id'],net) for cell in cells for net in set(cell['pins'].values())}
    pairs={(cells[a]['id'],cells[b]['id']) for a,b in coincidence}
    return {'cell_driver_load':graph_feature(cell_labels,endpoint_edges),
            'cell_net_bipartite':graph_feature(cell_labels+[139]*len(nets),bipartite),
            'cell_net_coincidence':graph_feature(cell_labels,coincidence),
            'endpoint_fanout_hist':dict(fanout),
            'cell_outdegree_hist':dict(Counter(str(len(targets)) for targets in cell_targets)),
            'physical_net_fanouts':dict(Counter(str(len(loads.get(net,[]))) for net in nets)),
            'required_input_count':sum(len(specs[c['type']]['inputs']) for c in cells),
            'cell_ids':[c['id'] for c in cells], 'incidences':sorted(incidence), 'cell_pairs':sorted(pairs,key=lambda p:(order(p[0]),order(p[1])))}


def raw_projection(n,edges,labels):
    if not isinstance(labels,list) or len(labels)!=n: raise ValueError('Missing labels; no role/type inference in pre-view')
    if not all(isinstance(x,int) and 0<=x<=140 for x in labels): raise ValueError('Invalid labels')
    cells=[i for i,x in enumerate(labels) if x<139]; ids={i:j for j,i in enumerate(cells)}
    if not cells: raise ValueError('No typed cells')
    adjacency=[set() for _ in labels]; pairs=set(); incidence=set()
    for a,b in edges:
        if not(0<=a<n and 0<=b<n) or a==b: continue
        adjacency[a].add(b);adjacency[b].add(a)
        if a in ids and b in ids: pairs.add(tuple(sorted((ids[a],ids[b]))))
        elif a in ids and b not in ids: incidence.add((str(a),f'n_{b}'))
        elif b in ids and a not in ids: incidence.add((str(b),f'n_{a}'))
    for i,neighbors in enumerate(adjacency):
        if i not in ids: pairs.update(itertools.combinations(sorted(ids[j] for j in neighbors if j in ids),2))
    return {'feature':graph_feature([labels[i] for i in cells],pairs),'cell_ids':[str(i) for i in cells],
            'incidences':sorted(incidence),
            'cell_pairs':sorted((str(cells[a]),str(cells[b])) for a,b in pairs)}


@lru_cache(None)
def repair_functions():
    path=HERE.parents[1]/'paper/scripts/evaluate_deterministic_repair_burden.py'
    names={'repair_operation_count','undirected_edges','infer_bipartite_roles','explicit_roles',
           'maximum_output_endpoint_matching','choose_imputed_cell','build_repaired_records'}
    constants={'REPAIR_OPERATION_FIELDS','REPAIR_ADAPTER_VERSION'}
    tree=ast.parse(path.read_text()); body=[ast.ImportFrom(module='__future__',names=[ast.alias(name='annotations')],level=0)]
    body.extend(n for n in tree.body if (isinstance(n,ast.FunctionDef) and n.name in names) or
                (isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id in constants for t in n.targets)))
    ns={'Counter':Counter,'defaultdict':defaultdict,'deque':deque}
    exec(compile(ast.fix_missing_locations(ast.Module(body=body,type_ignores=[])),str(path),'exec'),ns)
    assert names<=set(ns)
    return ns
