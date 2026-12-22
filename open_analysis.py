import marimo

__generated_with = "0.25.2"
app = marimo.App(width="full")


@app.cell
def _():
    import marimo as mo
    import pandas as pd
    import numpy as np
    import altair as alt

    return alt, mo, np, pd


@app.cell
def _(pd):
    url = "https://archive.ics.uci.edu/ml/machine-learning-databases/breast-cancer-wisconsin/wdbc.data"

    df = pd.read_csv(url, header=None)
    return (df,)


@app.cell
def _(df):
    features = [
        "radius", "texture", "perimeter", "area",
        "smoothness", "compactness", "concavity",
        "concave_points", "symmetry", "fractal_dimension"
    ]

    column_names = ["id", "diagnosis"] + [
        f"{feature}_{stat}"
        for stat in ["mean", "se", "worst"]
        for feature in features
    ]

    data = df.copy()
    data.columns = column_names
    return (data,)


@app.cell
def _(data, pd):
    #Data Quality Assessment

    quality_summary = pd.DataFrame({
        "Data quality indicator": [
            "Total observations",
            "Total columns",
            "Missing values",
            "Duplicate rows",
            "Duplicate IDs",
            "Numerical measurements"
        ],
        "Result": [
            data.shape[0],
            data.shape[1],
            data.isna().sum().sum(),
            data.duplicated().sum(),
            data["id"].duplicated().sum(),
            data.drop(columns=["id", "diagnosis"])
                .select_dtypes(include="number").shape[1]
        ]
    })

    return (quality_summary,)


@app.cell
def _(data):
    #Descriptive Statistics

    X = data.drop(columns=["id", "diagnosis"]).copy()

    diagnosis = data["diagnosis"].map({
        "B": "Benign",
        "M": "Malignant"
    })

    descriptive_stats = (
        X.describe()
        .T
        .round(4)
    )

    return X, descriptive_stats, diagnosis


@app.cell
def _(X, alt, diagnosis, pd):
    ### AI (Claude): the data PCA works on = Part 1's X, with readable measurement names
    _stat_label = {"mean": "Mean", "se": "SE", "worst": "Worst"}
    _theme_of = {  # our grouping of the ten base measurements, used to read the loadings
        "radius": "Size",
        "perimeter": "Size",
        "area": "Size",
        "compactness": "Concavity",
        "concavity": "Concavity",
        "concave points": "Concavity",
        "smoothness": "Contour",
        "symmetry": "Contour",
        "fractal dimension": "Contour",
        "texture": "Texture",
    }
    _base = [c.rsplit("_", 1)[0].replace("_", " ") for c in X.columns]
    _group = [_stat_label[c.rsplit("_", 1)[1]] for c in X.columns]
    p2_feat_info = pd.DataFrame(
        {
            "column": list(X.columns),
            "base": _base,
            "group": _group,
            "theme": [_theme_of.get(b, "Other") for b in _base],
            "name": [f"{b.title()} {g}" for b, g in zip(_base, _group)],
        }
    )

    p2_X = X.dropna().copy()
    p2_X.columns = p2_feat_info["name"].tolist()
    p2_diagnosis = diagnosis.loc[p2_X.index]

    # colours for Mean / SE / Worst: first three slots of the validated dark palette
    p2_group_scale = alt.Scale(
        domain=["Mean", "SE", "Worst"], range=["#338ced", "#e76624", "#00a888"]
    )
    return p2_X, p2_diagnosis, p2_feat_info, p2_group_scale


@app.cell
def _(p2_X):
    ### AI (Claude): standardise (z-score with the sample SD)
    p2_mean = p2_X.mean()
    p2_sd = p2_X.std(ddof=1)
    p2_Z = (p2_X - p2_mean) / p2_sd
    return p2_Z, p2_mean, p2_sd


@app.cell
def _(np, p2_Z, pd):
    ### AI (Claude): PCA by hand = eigen-decomposition of the correlation matrix
    _n, _p = p2_Z.shape
    p2_cov = pd.DataFrame(
        p2_Z.values.T @ p2_Z.values / (_n - 1), index=p2_Z.columns, columns=p2_Z.columns
    )  # covariance of standardised data = correlation matrix

    _vals, _vecs = np.linalg.eigh(p2_cov.values)
    _order = np.argsort(_vals)[::-1]
    _vals = np.clip(_vals[_order], 0, None)
    _vecs = _vecs[:, _order]
    # PC signs are arbitrary: make the largest |loading| of every PC positive
    _vecs = _vecs * np.sign(_vecs[np.abs(_vecs).argmax(axis=0), np.arange(_p)])

    p2_pc_names = [f"PC{i + 1}" for i in range(_p)]
    p2_eigvals = pd.Series(_vals, index=p2_pc_names, name="eigenvalue")
    p2_evr = p2_eigvals / p2_eigvals.sum()
    p2_cum = p2_evr.cumsum()
    p2_loadings = pd.DataFrame(_vecs, index=p2_Z.columns, columns=p2_pc_names)
    p2_scores = pd.DataFrame(p2_Z.values @ _vecs, index=p2_Z.index, columns=p2_pc_names)
    p2_var_table = pd.DataFrame(
        {
            "Component": p2_pc_names,
            "Eigenvalue": p2_eigvals.values.round(3),
            "Explained variance (%)": (p2_evr.values * 100).round(2),
            "Cumulative (%)": (p2_cum.values * 100).round(2),
        }
    )
    return p2_cov, p2_cum, p2_eigvals, p2_evr, p2_loadings, p2_pc_names, p2_scores, p2_var_table


@app.cell
def _(data, np, p2_X, p2_Z, p2_cov, p2_cum, p2_eigvals, p2_evr, p2_loadings, p2_scores, quality_summary):
    ### Written entirely by AI. Adapted from the group's similarity and neighbourhood calculations.
    import json as _json

    _z = p2_Z.to_numpy()
    _scores = p2_scores.to_numpy()
    _n, _p = _scores.shape
    _iu = np.triu_indices(_n, 1)
    _sq = (_z ** 2).sum(axis=1)
    _full = np.maximum(0, _sq[:, None] + _sq - 2 * (_z @ _z.T))
    _original = np.sqrt(_full[_iu])
    np.fill_diagonal(_full, np.inf)
    _reference = np.argsort(_full, axis=1)[:, :10]
    _rows = np.arange(_n)[:, None]
    _dist = np.zeros_like(_full)
    np.fill_diagonal(_dist, np.inf)
    _metrics = []
    for _v in _scores.T:
        _dist += (_v[:, None] - _v) ** 2
        _r = np.corrcoef(_original, np.sqrt(_dist[_iu]))[0, 1]
        _closest = np.argpartition(_dist, 9, axis=1)[:, :10]
        _mask = np.zeros_like(_dist, dtype=bool)
        _mask[_rows, _closest] = True
        _metrics.append([float(_r), float(_mask[_rows, _reference].mean())])
    _raw = np.linalg.eigvalsh(p2_X.cov())
    _labels = data.loc[p2_X.index]
    nucleus_data = _json.dumps(dict(
        ids=_labels.id.astype(str).tolist(), y=_labels.diagnosis.tolist(),
        names=list(p2_X.columns), x=p2_X.values.tolist(),
        s=_scores.round(11).tolist(), v=p2_evr.tolist(), cum=p2_cum.tolist(),
        eig=p2_eigvals.tolist(), load=p2_loadings.values.T.tolist(),
        corr=p2_cov.values.tolist(), metrics=_metrics, raw=float(_raw[-1]/_raw.sum()),
        checks=quality_summary.Result.astype(int).tolist(),
        pairs=int((np.abs(p2_cov.values[np.triu_indices(_p,1)]) > .9).sum())
    ), separators=(',', ':'), allow_nan=False)
    return (nucleus_data,)


@app.cell
def _(mo, nucleus_data):
    ### Written entirely by AI. Single interactive display for all three group contributions.
    _page = r"""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>NUCLEUS · Group 5 | Principal component analysis</title>
<style>
*{box-sizing:border-box}body{margin:0;color-scheme:dark;--teal:#40ebd3;--pink:#ff849f;--muted:#aac1d9;--line:#243d56;background:radial-gradient(ellipse at 30% 20%,#10273e,transparent 58%),#061221;color:#f3f8ff;font:15px/1.48 Arial,sans-serif}main{max-width:1510px;margin:auto;padding:0 3vw 15px}header,.row,.flex,nav,footer{display:flex;align-items:center;gap:10px;flex-wrap:wrap}header,.row,footer{justify-content:space-between}header{min-height:74px;padding:10px 0;border-bottom:1px solid var(--line)}.brand{letter-spacing:.23em;font-size:21px;font-weight:700}small,.tag{font:bold 11px/1.6 monospace;letter-spacing:1.55px;color:var(--teal);text-transform:uppercase}p,footer,.soft{color:var(--muted);margin:7px 0}footer,.soft{font-size:13px}a{color:var(--teal)}button,select{cursor:pointer;border:1px solid #33516b;background:#10273d;border-radius:9px;color:#dfedff;font:inherit;padding:7px 12px;max-width:100%}button:hover,select:hover{border-color:var(--teal)}button.on{color:#051d25;background:var(--teal);border-color:transparent;font-weight:bold}nav{gap:4px;padding:12px 0}nav button{background:transparent;border-color:transparent;color:var(--muted);font-size:14px}nav button.on{background:#113842;color:var(--teal);border-color:#266561}h1,h2{letter-spacing:-.03em;line-height:1.13;margin:0;font-weight:550}h1{font-size:clamp(25px,2.4vw,36px)}h2{font-size:21px}#intro{margin-bottom:13px}.grid{display:grid;grid-template-columns:minmax(0,2.1fr) minmax(310px,1fr);gap:14px}.card{background:#0d2136;border:1px solid var(--line);border-radius:18px;min-width:0;padding:19px}.stage{background:radial-gradient(ellipse at 50% 50%,#103650,#0a1c30 74%);display:flex;flex-direction:column;justify-content:space-between;overflow:hidden}.stack{display:flex;flex-direction:column;gap:14px}.stack article:last-child{flex:1}.plot{position:relative;min-height:315px;height:clamp(315px,43vh,570px);flex:1}canvas{position:absolute;width:100%;height:100%;touch-action:none;cursor:grab}#tip{position:absolute;pointer-events:none;background:#031423ef;border:1px solid #6090a0;padding:8px 11px;border-radius:9px;font-size:13px;white-space:pre-line}.metric{font-size:32px;letter-spacing:-1px;font-weight:bold}.num{font-variant-numeric:tabular-nums;color:var(--teal)}.pink{color:var(--pink)}.track{background:#233e58;height:7px;border-radius:9px;overflow:hidden;margin:6px 0 11px}.track i{display:block;height:100%;background:var(--teal)}input{accent-color:var(--teal);width:100%;margin:12px 0;cursor:pointer}.mini{font-size:13px;gap:6px}.mini button{padding:5px 10px}.stats{display:grid;grid-template-columns:repeat(3,1fr);gap:8px;margin:12px 0}.stats div{padding:10px;background:#15324c;border-radius:10px;font-size:12px;color:#bfd0de}.stats b{font-size:21px;display:block;color:white}#guide{margin:10px 0;font-size:14px}footer{margin-top:12px}summary{cursor:pointer;color:var(--teal)}details{border-top:1px solid var(--line);padding:10px 0}#chart svg{width:100%;max-height:54vh;display:block}#chart{margin:10px 0}.heat{display:grid;grid-template-columns:95px repeat(10,1fr);gap:3px;align-items:stretch;font-size:12px;text-align:right}.heat button{padding:0;border:0;border-radius:5px;min-height:clamp(26px,4vh,42px);font-size:12px}.heat span{align-self:center}.heat button:hover{outline:2px solid white}.list{max-height:43vh;overflow:auto}table{width:100%;font-size:13px;text-align:right;border-collapse:collapse}td,th{padding:6px;border-bottom:1px solid var(--line)}td:first-child,th:first-child{text-align:left}.call{font-size:18px;margin:12px 0;color:white}.pill{padding:4px 10px;background:#16314a;border-radius:12px}button:disabled{opacity:.5}#tools:empty{display:none}.stage [hidden],[hidden]{display:none!important}
@media(max-width:900px){.grid{grid-template-columns:1fr}.plot{height:390px}.brand{font-size:17px}.card{padding:13px}nav{flex-wrap:nowrap;overflow-x:auto}nav button{white-space:nowrap}header{gap:3px}.heat{grid-template-columns:70px repeat(10,1fr);gap:2px;font-size:10px}.heat button{font-size:10px}.team{font-size:12px}#chart svg{max-height:none}}@media(max-width:550px){.heat button{font-size:0}.plot{height:320px}header small{letter-spacing:.5px}.flex{gap:6px}.grid{gap:9px}#chart{overflow:auto}#chart svg{min-width:490px}}
@media(min-width:901px) and (max-height:900px){header{min-height:56px;padding:5px 0}nav{padding:7px 0}.card{padding:14px}.stack{gap:10px}.plot{min-height:275px;height:38vh}#intro{margin:5px 0 9px}footer{margin:7px 0 0}main{padding-bottom:5px}#chart svg{max-height:46vh}.heat button{min-height:3.5vh}}
#question{display:flex;align-items:center;gap:18px;border-left:3px solid var(--teal);background:#102b42;padding:10px 15px;margin-top:8px;border-radius:4px 12px 12px 4px}#question small{white-space:nowrap}#question strong{font:500 clamp(16px,1.42vw,21px)/1.32 Arial,sans-serif}body:has(#cloud) h1#heading{font-size:23px} @media(max-width:900px){#question{display:block}#question strong{display:block}} @media(min-width:901px) and (max-height:800px){#question{padding:6px 12px}#question strong{font-size:16px}.card{padding:10px}#intro{margin:2px 0 6px}.plot{min-height:250px;height:34vh}}
</style>
<main><header><div class="brand flex"><svg width="43" height="43" viewBox="-25 -25 50 50" id="mark"><circle r="4" fill="#40ebd3"/></svg>NUCLEUS</div><small>Group 5 · Applied Statistics · Week 10</small><span class="team">Humphrey Chiranda &nbsp;·&nbsp; Sushanth Tambe &nbsp;·&nbsp; Bayim Huseynzade</span></header><div id="question"><small>Research question</small><strong>Can we reduce 30 cell nucleus measurements to fewer dimensions while preserving meaningful patterns and similarities between samples?</strong></div>
<nav id="nav" aria-label="Dashboard"></nav><h1 id="heading"></h1><p id="intro"></p>
<div class="grid"><article class="card stage"><div class="flex mini" id="tools"></div>
<div class="plot" id="plot"><canvas id="cloud" tabindex="0" aria-label="PCA projection. Use arrow keys to select a sample"></canvas><div id="tip" hidden></div></div>
<div id="chart"></div><div id="key" class="row soft"></div></article>
<aside class="stack"><article class="card" id="info"></article>
<article class="card"><div class="row"><small>Dimension simulator</small><b class="num" id="count"></b></div>
<input id="slider" type="range" min="2" max="30" value="10" aria-label="Components retained">
<div class="row mini" id="presets"></div><div id="summary" aria-live="polite"></div></article></aside></div>
<footer><span>Wisconsin Diagnostic Breast Cancer · 569 samples · 30 measurements</span><a href="https://doi.org/10.24432/C5DW2B" target="_blank" rel="noopener">UCI · Wolberg et al. (1993) ↗</a></footer></main>
<script>
// ### Written entirely by AI
const D=__DATA__, $=id=>document.getElementById(id),P=D.s,N=P.length,all=P.map((_,i)=>i),C='#40ebd3',R='#ff849f',Y='#ffd173',V='#b29aff',pct=x=>(100*x).toFixed(1)+'%',avg=a=>a.reduce((x,y)=>x+y,0)/a.length;
const groups=['B','M'].map(l=>all.filter(i=>D.y[i]===l)),lab=i=>D.y[i]=='B'?'Benign':'Malignant',names=['Projection','Measurements','Correlations','PCA & loadings','Neighbours','Distances','Verdict'];
let tab=0,k=10,sel=0,mode=3,spin=!matchMedia('(prefers-reduced-motion: reduce)').matches,angle=-.55,tilt=.34,zoom=1,filter='All',ax=0,ay=1,feature=7,pc=0,a=0,b=2,vectors=false,coords=[],drag=null,hover=-1;
for(let j=0;j<6;j++)$('mark').innerHTML+='<ellipse rx="21" ry="10" fill="none" stroke="'+(j%2?C:R)+'" transform="rotate('+30*j+')"/>';
const btn=(label,action,on=false)=>'<button class="'+(on?'on':'')+'" onclick="'+action+'">'+label+'</button>';
const pick=(label,options,value,action)=>'<label>'+label+' <select onchange="'+action+'">'+options.map((n,i)=>'<option value="'+i+'" '+(i===value?'selected':'')+'>'+n+'</option>').join('')+'</select></label>';
const sample=()=>pick('Sample',D.ids.map((v,i)=>v+(tab===0&&filter==="Hide labels"?"":" · "+lab(i))),sel,'sel=+this.value;render()');
function stats(rows){return '<div class="stats">'+rows.map(([t,v])=>'<div>'+t+'<b>'+v+'</b></div>').join('')+'</div>'}
function changeK(value){k=+value;$('slider').value=k;update();if(tab>=3)render()}
$('slider').oninput=e=>changeK(e.target.value);
function update(){
 $('count').textContent=k+' / 30 PCs';
 $('presets').innerHTML=[2,3,6,10,30].map(i=>btn(i+'D','changeK('+i+')',k===i)).join('');
 let [r,n]=D.metrics[k-1],v=D.cum[k-1];
 $('summary').innerHTML=[['Variance retained',pct(v),v,C],['10 nearest neighbours kept',pct(n),n,V]].map(([t,w,u,c])=>'<div class="row mini">'+t+'<b>'+w+'</b></div><div class="track"><i style="width:'+100*u+'%;background:'+c+'"></i></div>').join('')+'<div class="row mini">Distance correlation <b>'+r.toFixed(4)+'</b></div><div class="soft">'+pct(Math.max(0,1-v))+' variance lost · '+pct(1-k/30)+' fewer dimensions</div>';
}
const pages=[
['Breast cancer samples in PCA space','Breast cancer data · Principal component analysis (PCA) of 30 nuclear measurements. Each point represents one breast mass sample.'],
['How do the measurements differ?','Compare the share of each diagnosis group in the same measurement intervals.'],
['Which measurements overlap?','Select a cell to inspect the Pearson correlation between two mean measurements.'],
['How many components are enough?','Set a variance target or adjust the simulator. Select a principal component to see its strongest weights.'],
['Who stays close after compression?','Select a sample and move the dimension slider. Lines show how membership of its ten nearest neighbours changes.'],
['Do distances tell the whole story?','Compare all 161,596 sample pairs. A high correlation can coexist with a change in nearest neighbours.'],
['Ten components retain most of the variation','The right projection depends on whether we want a visual overview or a faithful record of local similarities.']];
function render(){
 $('nav').innerHTML=names.map((n,i)=>btn(n,'tab='+i+';render()',i===tab)).join('');
 $('heading').textContent=pages[tab][0];$('intro').textContent=pages[tab][1];$('tip').hidden=true;
 $('plot').hidden=tab!==0&&tab!==4;$('chart').hidden=!$('plot').hidden;
 let tools='',info='',chart='',key='';
 if(tab===0){
 let axes=D.v.map((_,i)=>'PC'+(i+1));
 tools=btn('2D','mode=2;spin=false;render()',mode===2)+btn('3D','mode=3;render()',mode===3)+(mode===3?btn(spin?'Ⅱ Pause':'▷ Orbit','spin=!spin;render()'):pick('X',axes,ax,'if(+this.value===ay)ay=ax;ax=+this.value;render()')+pick('Y',axes,ay,'if(+this.value===ax)ax=ay;ay=+this.value;render()')+btn('Vectors','vectors=!vectors;render()',vectors))+pick('Show',['All','Benign','Malignant','Hide labels'],['All','Benign','Malignant','Hide labels'].indexOf(filter),"filter=this.options[this.selectedIndex].text;sel=visible().includes(sel)?sel:visible()[0];render()")+btn('−','zoom=Math.max(.4,zoom/1.2);draw()')+btn('+','zoom=Math.min(5,zoom*1.2);draw()')+btn('Reset','angle=-.55;tilt=.34;zoom=1;filter=\'All\';ax=0;ay=1;render()');
 let v=mode===3?D.cum[2]:D.v[ax]+D.v[ay];
 info='<small>Projection · '+mode+'D</small><div class="metric">'+pct(v)+' <span class="soft">of total variance</span></div><p id="guide">'+(mode===3?'Drag to rotate. Select a point to follow its neighbours.':'Change axes to explore other patterns. The simulator always uses the first k components.')+'</p>'+sample()+'<div class="soft">'+[0,1,2].map(j=>'PC'+(j+1)+' '+P[sel][j].toFixed(2)).join(' &nbsp; · &nbsp; ')+'</div>'+btn('Trace neighbours →','tab=4;render()');
 key=(filter==='Hide labels'?'All samples in blue':'<span style="color:'+C+'">● Benign · '+groups[0].length+'</span><span style="color:'+R+'">◆ Malignant · '+groups[1].length+'</span>')+'<span>Scroll to zoom · Click to select</span>';
 }
 if(tab===4){
 let old=nearest(30),now=nearest(k),kept=old.filter(i=>now.includes(i)).length;
 tools=sample()+btn('Next','sel=(sel+1)%N;render()')+btn('View in 3D','tab=0;mode=3;filter=\'All\';zoom=1;render()');
 info='<small>Sample '+D.ids[sel]+' · '+k+'D</small><div class="metric">'+kept+' of 10 retained</div>'+stats([['Kept',kept],['Lost',10-kept],['New',10-kept]])+'<p class="soft">The map stays on PC1 and PC2. Membership uses the first '+k+' components. The closest sample in 30D is '+D.ids[old[0]]+' and in '+k+'D is '+D.ids[now[0]]+'.</p>';
 key='<span style="color:'+Y+'">◆ Selected</span><span style="color:'+C+'">● Kept</span><span style="color:'+R+'">− Lost</span><span style="color:'+V+'">+ New</span>';
 }
 if(tab===1){
 tools=pick('Measurement',D.names,feature,'feature=+this.value;render()');
 let x=D.x.map(r=>r[feature]),lo=Math.min(...x),hi=Math.max(...x),m=groups.map(g=>avg(g.map(i=>x[i]))),bins=groups.map(g=>{let h=Array(20).fill(0);g.forEach(i=>h[Math.min(19,Math.floor(20*(x[i]-lo)/(hi-lo)))]+=1/g.length);return h}),mx=Math.max(...bins.flat());
 chart=svg(grid(mx)+bins.map((h,j)=>h.map((v,i)=>rect(52+i*31+j*14,328-290*v/mx,13,290*v/mx,j?R:C,lab(groups[j][0])+' · '+pct(v)+' · '+[i,i+1].map(t=>(lo+(hi-lo)*t/20).toPrecision(3)).join(' – '))).join('')).join('')+Array.from({length:6},(_,i)=>txt(52+i*124,350,(lo+(hi-lo)*i/5).toPrecision(3))).join('')+txt(355,385,D.names[feature]));
 key='<span style="color:'+C+'">● Benign · '+pct(groups[0].length/N)+'</span><span style="color:'+R+'">◆ Malignant · '+pct(groups[1].length/N)+'</span>Share within each group';
 info='<small>Group averages</small><p>Benign &nbsp; <b class="num">'+m[0].toPrecision(4)+'</b></p><p>Malignant &nbsp; <b class="pink">'+m[1].toPrecision(4)+'</b></p><p>The malignant mean is '+pct(Math.abs(m[1]/m[0]-1))+(m[1]>=m[0]?' higher':' lower')+' than the benign mean.</p><details><summary>Descriptive statistics</summary><p>Overall mean '+avg(x).toPrecision(4)+' · SD '+Math.sqrt(x.reduce((s,v)=>s+(v-avg(x))**2,0)/(N-1)).toPrecision(4)+' · Median '+[...x].sort((a,b)=>a-b)[284].toPrecision(4)+'</p>SE means standard error. Worst averages the three largest values.</details>';
 }
 if(tab===2){
 let n=D.names.slice(0,10).map(t=>t.replace(' Mean',''));
 chart='<div class="heat"><span></span>'+n.map((l,i)=>'<span style="text-align:center">'+(i+1)+'</span>').join('')+n.map((t,i)=>'<span>'+(i+1)+' '+t+'</span>'+n.map((l,j)=>{let r=D.corr[i][j];return '<button title="'+t+' × '+l+' '+r.toFixed(4)+'" style="background:color-mix(in srgb,'+(r<0?V:C)+' '+Math.abs(r)*100+'%,#152a46);color:'+(Math.abs(r)>.49?'#001323':'white')+';'+(i===a&&j===b?'outline:2px solid #fff':'')+'" onclick="a='+i+';b='+j+';render()">'+r.toFixed(2)+'</button>'}).join('')).join('')+'</div>';
 key='Columns follow the row numbers · Purple negative · Teal positive';
 info='<small>Mean measurements</small><h2>'+n[a]+' × '+n[b]+'</h2><div class="metric num">r = '+D.corr[a][b].toFixed(4)+'</div><p>'+ (a===b?'Each variable correlates perfectly with itself.':'Radius, perimeter and area share information about size. PCA combines correlated measurements into uncorrelated axes.')+'</p><div class="soft">Across all 30 variables, '+D.pairs+' of 435 pairs have |r| above 0.9.</div>';
 }
 if(tab===3){
 tools=pick('Inspect',D.v.map((_,i)=>'PC'+(i+1)),pc,'pc=+this.value;render()')+[.85,.9,.95,.99].map(t=>btn(pct(t),'changeK(D.cum.findIndex(x=>x>='+t+')+1)')).join('');
 chart=svg(grid(1)+D.v.map((v,i)=>'<g onclick="pc='+i+';render()" style="cursor:pointer">'+rect(53+21*i,328-290*v,17,290*v,i<k?C:'#6785a6','PC'+(i+1)+' · '+pct(v))+txt(61+21*i,351,i+1)+'</g>').join('')+'<polyline fill="none" stroke="'+Y+'" stroke-width="2.5" points="'+D.cum.map((v,i)=>(61+i*21)+','+(328-290*v)).join(' ')+'"/>'+D.cum.map((v,i)=>'<circle cx="'+(61+i*21)+'" cy="'+(328-290*v)+'" r="'+(i===k-1?6:3)+'" fill="'+Y+'"><title>'+pct(v)+'</title></circle>').join('')+txt(360,382,'Principal component'));
 key='Bars · individual variance   /   Gold · cumulative variance   /   Teal · retained';
 info='<small>PC'+(pc+1)+' · '+pct(D.v[pc])+' of variation</small><h2>'+(['Size and irregularity','Contour complexity vs size','Within-image variation','Texture'][pc]||'Strongest weights')+'</h2>'+topWeights(pc).map(i=>'<div class="row soft">'+D.names[i]+'<b class="num">'+D.load[pc][i].toFixed(3)+'</b></div>').join('')+'<details><summary>Standardisation & selection</summary>Raw PC1 explains '+pct(D.raw)+' as large-scale variables dominate. We centre each feature and divide by its sample SD. Keeping eigenvalues above 1 gives '+D.eig.filter(x=>x>1).length+' PCs. The least well represented feature retains '+pct(Math.min(...D.names.map((_,i)=>D.eig.slice(0,k).reduce((s,e,j)=>s+e*D.load[j][i]**2,0))))+' at this setting.</details>';
 }
 if(tab===5){
 let pairs=[],seed=41,rand=()=>((seed=seed*16807%2147483647)/2147483647);
 for(let t=0;t<2000;t++){let i=Math.floor(rand()*N),j=(i+1+Math.floor(rand()*(N-1)))%N;pairs.push([dist(i,j,30),dist(i,j,k)])}
 let mx=Math.ceil(Math.max(...pairs.map(r=>r[0])));
 chart=svg('<path d="M170 22V332H480 M170 332L480 22" fill="none" stroke="#b6cee0" stroke-dasharray="4 4"/>'+pairs.map(([x,y])=>'<circle cx="'+(170+310*x/mx)+'" cy="'+(332-310*y/mx)+'" r="2" fill="'+C+'" opacity=".5"><title>'+x.toFixed(2)+' → '+y.toFixed(2)+'</title></circle>').join('')+Array.from({length:6},(_,i)=>txt(170+i*62,353,(mx*i/5).toFixed(1))+txt(145,337-i*62,(mx*i/5).toFixed(1))).join('')+txt(330,385,'Original Euclidean distance · 30D')+'<text transform="translate(95 180) rotate(-90)" text-anchor="middle" fill="white">Distance in '+k+'D</text>');
 key='Shepard diagram · 2,000 sampled pairs for display · Dashed line marks equal distances';
 info='<small>Global vs local similarity</small><table><tr><th>PCs</th><th>Distance r</th><th>10 kept¹</th></tr>'+[...new Set([2,3,10,k])].map(i=>'<tr><td>'+i+'</td><td>'+D.metrics[i-1][0].toFixed(4)+'</td><td>'+pct(D.metrics[i-1][1])+'</td></tr>').join('')+'</table><p class="soft">¹ Average share of the original ten nearest neighbours retained. Points below the line represent pairs that moved closer.</p>';
 }
 if(tab===6){
 chart='<small>Group 5 · Findings</small><h1 style="margin:15px 0">30 measurements → 10 components</h1>'+stats([['Variance retained',pct(D.cum[9])],['Neighbours kept',pct(D.metrics[9][1])],['Fewer dimensions','66.7%']])+'<p class="call">Use two or three components to see the broad pattern. Use ten when local similarities matter.</p><p>In 2D the distance correlation is '+D.metrics[1][0].toFixed(3)+', yet only '+pct(D.metrics[1][1])+' of the original neighbours remain on average. A clear visual pattern can hide substantial local changes.</p><p>Malignant samples tend to score higher on PC1. The groups overlap. Diagnosis was excluded from PCA, and these sample patterns do not establish diagnostic accuracy.</p>';
 key=btn('Explore again','tab=0;render()');
 info='<small>Data & method</small><p>Wolberg, Street and Mangasarian at the University of Wisconsin used digitised images of fine needle aspirates from breast masses.</p><details><summary>Quality checks and PCA</summary>'+D.checks[2]+' missing entries · '+D.checks[3]+' duplicate rows · '+D.checks[4]+' duplicate IDs. We excluded IDs and diagnosis, standardised all 30 measures and decomposed their correlation matrix. Each component combines the original features. Reducing dimensions does not reduce collection requirements.</details>';
 }
 $('tools').innerHTML=tools;$('info').innerHTML=info;$('key').innerHTML=key;$('chart').innerHTML=chart;hover=-1;draw()
}
function svg(s){return '<svg viewBox="0 0 720 400">'+s+'</svg>'}
function txt(x,y,t){return '<text x="'+x+'" y="'+y+'" text-anchor="middle" fill="#c6d9eb" font-size="13">'+t+'</text>'}
function rect(x,y,w,h,c,t){return '<rect x="'+x+'" y="'+y+'" width="'+w+'" height="'+h+'" fill="'+c+'" rx="3"><title>'+t+'</title></rect>'}
function grid(m){return Array.from({length:6},(_,i)=>'<path d="M52 '+(328-58*i)+'h630" stroke="#28425a"/>'+txt(24,332-58*i,Math.round(m*i*20)+'%')).join('')}
function topWeights(j){return D.names.map((_,i)=>i).sort((a,b)=>Math.abs(D.load[j][b])-Math.abs(D.load[j][a])).slice(0,5)}
function dist(i,j,d){let s=0;for(let t=0;t<d;t++)s+=(P[i][t]-P[j][t])**2;return Math.sqrt(s)}
function nearest(d){let ds=all.map(i=>dist(i,sel,d));return all.filter(i=>i!==sel).sort((i,j)=>ds[i]-ds[j]).slice(0,10)}
function visible(){return all.filter(i=>!['Benign','Malignant'].includes(filter)||filter===lab(i))}
const canvas=$('cloud'),g=canvas.getContext('2d');
function draw(){
 if(tab!==0&&tab!==4)return;
 const w=canvas.clientWidth,h=canvas.clientHeight;if(!w||!h)return;
 let d=Math.min(devicePixelRatio,2);if(canvas.width!==Math.round(w*d)||canvas.height!==Math.round(h*d)){canvas.width=Math.round(w*d);canvas.height=Math.round(h*d)}
 g.setTransform(d,0,0,d,0,0);g.clearRect(0,0,w,h);
 let local=tab===4,three=!local&&mode===3,old=local?nearest(30):[],now=local?nearest(k):[],ids=local?[...new Set([sel,...old,...now])]:visible(),x=local||three?0:ax,y=local||three?1:ay;
 let bounds=j=>{let vs=(local?ids:all).map(i=>P[i][j]);return [Math.min(...vs),Math.max(...vs)]};
 let [l,r]=bounds(x),[u,v]=bounds(y),scale=Math.min((w-65)/(r-l),(h-55)/(v-u))*(local?1:zoom);
 let co=Math.cos(angle),si=Math.sin(angle),ct=Math.cos(tilt),st=Math.sin(tilt);
 function project(X,Y,Z=0){
 if(!three)return [w/2+(X-(l+r)/2)*scale,h/2-(Y-(v+u)/2)*scale,0];
 let f=si*(X-3)+co*Z,z=ct*f+st*(Y-1),s=zoom*Math.min((w-54)/27,(h-42)/26);
 return [w/2+s*(co*(X-3)-si*Z),h/2-s*(ct*(Y-1)-st*f),z]}
 function line(p,q,c){g.strokeStyle=c;g.beginPath();g.moveTo(...p.slice(0,2));g.lineTo(...q.slice(0,2));g.stroke()}
 function label(p,t,c){g.fillStyle=c;g.font='12px Arial';g.fillText(t,Math.min(w-38,Math.max(3,p[0]+3)),Math.max(14,Math.min(h-5,p[1]-4)))}
 if(three){
 for(let j=-8;j<=16;j+=2)line(project(j,-8,-8),project(j,-8,10),'#21415a');
 for(let j=-8;j<=10;j+=2)line(project(-8,-8,j),project(16,-8,j),'#21415a');
 [[16,0,0],[0,13,0],[0,0,10]].forEach((a,i)=>{let p=project(...a);line(project(0,0),p,'#7596ab');label(p,'PC'+(i+1),'#d0e3ff')})
 }else{
 for(let j=0;j<=5;j++){let X=l+j*(r-l)/5,Y=u+j*(v-u)/5,p=project(X,Y);line([p[0],14],[p[0],h-24],'#203d56');line([32,p[1]],[w,p[1]],'#203d56');label([p[0]-10,h],X.toFixed(1),'#9db8ce');label([0,p[1]+6],Y.toFixed(1),'#9db8ce')}
 label([0,16],'PC'+(y+1),C);label([w-42,h],'PC'+(x+1),C);
 }
 coords=[];ids.forEach(i=>coords[i]=project(P[i][x],P[i][y],P[i][2]));
 let color=i=>local?(i===sel?Y:old.includes(i)?now.includes(i)?C:R:V):filter==='Hide labels'?'#86d8ff':D.y[i]==='B'?C:R;
 if(local)for(let i of ids){g.setLineDash(now.includes(i)?[]:[4,4]);line(coords[sel],coords[i],color(i)+'99')}g.setLineDash([]);
 for(let i of ids.sort((a,b)=>coords[a][2]-coords[b][2])){
 let [X,Y1,z]=coords[i],radius=local?8:Math.max(2.5,4+z*.12),c=color(i);
 g.fillStyle=c;g.shadowColor=c;g.shadowBlur=6;g.globalAlpha=.87;g.beginPath();
 if(local?i===sel:filter!=='Hide labels'&&D.y[i]==='M'){radius*=1.23;g.moveTo(X-radius,Y1);g.lineTo(X,Y1-radius);g.lineTo(X+radius,Y1);g.lineTo(X,Y1+radius);g.closePath()}else g.arc(X,Y1,radius,0,7);g.fill();g.shadowBlur=0;g.globalAlpha=1;
 if(i===hover||i===sel){g.strokeStyle='white';g.beginPath();g.arc(X,Y1,radius+4,0,7);g.stroke()}
 }
 if(!three&&!local&&vectors){
 let top5=D.names.map((_,i)=>i).sort((a,b)=>Math.hypot(D.load[x][b],D.load[y][b])-Math.hypot(D.load[x][a],D.load[y][a])).slice(0,3);
 top5.forEach((i,j)=>{let p=project(D.load[x][i]*Math.min(r-l,v-u)*.55,D.load[y][i]*Math.min(r-l,v-u)*.55);line(project(0,0),p,Y);label([p[0],p[1]-j*16],D.names[i],Y)})
 }
}
function hit(e){let id=-1,best=15;coords.forEach(([x,y],i)=>{let n=Math.hypot(x-e.offsetX,y-e.offsetY);if(n<best){best=n;id=i}});return id}
canvas.onpointerdown=e=>{drag=[e.clientX,e.clientY,false];canvas.setPointerCapture(e.pointerId);if(spin&&tab===0){spin=false;render()}};
canvas.onpointermove=e=>{
 if(drag){let dx=e.clientX-drag[0],dy=e.clientY-drag[1];if(Math.abs(dx)+Math.abs(dy)>3||drag[2]){drag=[e.clientX,e.clientY,true];if(mode===3&&tab===0){angle+=dx*.012;tilt=Math.min(1.5,Math.max(-1.5,tilt+dy*.01));draw()}}return}
 hover=hit(e);let t=$('tip');t.hidden=hover<0;
 if(hover>=0){t.style.left=Math.max(0,Math.min(e.offsetX+12,canvas.clientWidth-180))+'px';t.style.top=Math.max(0,e.offsetY-85)+'px';t.textContent=D.ids[hover]+(filter==='Hide labels'&&tab===0?'':' · '+lab(hover))+'\n'+(tab===4?'30D distance '+dist(hover,sel,30).toFixed(2)+'\n'+k+'D distance '+dist(hover,sel,k).toFixed(2):(mode===3?[0,1,2]:[ax,ay]).map(j=>'PC'+(j+1)+' '+P[hover][j].toFixed(2)).join('\n'))}
 draw()
};
canvas.onpointerup=e=>{if(drag&&!drag[2]&&hit(e)>=0){sel=hit(e);render()}drag=null};
canvas.onpointercancel=()=>drag=null;canvas.onpointerleave=()=>{hover=-1;$('tip').hidden=true;draw()};
canvas.onwheel=e=>{if(tab===0){e.preventDefault();zoom=Math.max(.4,Math.min(5,zoom*Math.exp(-e.deltaY*.001)));draw()}};
canvas.onkeydown=e=>{if(['ArrowRight','ArrowLeft'].includes(e.key)){let ids=tab===4?all:visible();sel=ids[(ids.indexOf(sel)+(e.key==='ArrowRight'?1:-1)+ids.length)%ids.length];render()}};
let last=0;function frame(t){if(tab===0&&spin&&mode===3&&hover<0&&!drag&&t-last>30){angle+=Math.min(60,t-last)*.00031;draw();last=t}requestAnimationFrame(frame)}
new ResizeObserver(draw).observe(canvas);update();render();requestAnimationFrame(frame)
</script></html>
"""
    mo.iframe(_page.replace("__DATA__", nucleus_data), height="96vh")
    return


if __name__ == "__main__":
    app.run()
