"""Annexe de code du mémoire de Maxens Beauchet sur la gestion active sous contrainte du label ISR.

H1 porte sur les positions qualifiées du classeur v7. H2 à H6 reprennent les
calculs et les protocoles des cinq archives de reproduction du mémoire.
Consulter README.md pour les sources et les commandes.
"""
import argparse
import csv
import json
import math
import shutil
import tempfile
from collections import defaultdict
from datetime import date
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from openpyxl import load_workbook
from scipy.stats import t as student_t


# H1 — Composition au 30 juin 2026

def executer_h1(classeur, dossier):
    """Calculer les indicateurs sur les actions directes positives de la coupe H1."""
    fonds = ("A01", "A05", "A06", "A11", "A12", "B02", "C01", "C02")
    couples = ("A01/C02", "A05/C01", "A06/C01", "A11/C01", "A12/C02",
               "B02/C02", "A01/B02", "A12/B02")
    poids = {fonds_id: {} for fonds_id in fonds}
    secteurs = {fonds_id: defaultdict(float) for fonds_id in fonds}
    livre = load_workbook(classeur, read_only=True, data_only=True)
    try:
        # Colonnes du feuillet Positions_H1, dans l'ordre de la version 7.
        for ligne in livre["Positions_H1"].iter_rows(min_row=32, values_only=True):
            identifiant, poids_points = ligne[0], ligne[2]
            if identifiant not in poids or poids_points in (None, 0):
                continue
            if ligne[4].date() != date(2026, 6, 30):
                raise ValueError(f"Date de portefeuille incohérente pour {identifiant}")
            if ligne[14] != "Action" or poids_points < 0:
                continue
            cle = ligne[15]
            if not cle or cle in poids[identifiant]:
                raise ValueError(f"Clé action manquante ou répétée pour {identifiant} : {cle}")
            poids[identifiant][cle] = poids_points / 100
            secteurs[identifiant][ligne[11] or "Non classé"] += poids_points / 100
    finally:
        livre.close()

    concentration = {}
    for identifiant in fonds:
        poche = sum(poids[identifiant].values())
        if poche <= 0:
            raise ValueError(f"Poche actions vide pour {identifiant}")
        portefeuille = {cle: w / poche for cle, w in poids[identifiant].items()}
        poids[identifiant] = portefeuille
        secteurs[identifiant] = {nom: w / poche for nom, w in secteurs[identifiant].items()}
        hhi = 10000 * sum(w * w for w in portefeuille.values())
        concentration[identifiant] = {
            "poche_actions": poche,
            "nombre_actions": len(portefeuille),
            "top_10": sum(sorted(portefeuille.values(), reverse=True)[:10]),
            "hhi": hhi,
            "nombre_effectif": 10000 / hhi,
            "plus_forte_action": max(portefeuille.values()),
        }

    distances = {}
    for couple in couples:
        a, b = [poids[k] for k in couple.split("/")]
        distance = sum(abs(a.get(k, 0) - b.get(k, 0)) for k in a.keys() | b.keys()) / 2
        distances[couple] = {
            "distance": distance, "recouvrement": 1 - distance,
            "communes": len(a.keys() & b.keys()), "fonds_seul": len(a.keys() - b.keys()),
            "comparateur_seul": len(b.keys() - a.keys()),
        }
    resultat = {"concentration": concentration, "secteurs": secteurs, "distances": distances}
    (dossier / "resultats_h1.json").write_text(
        json.dumps(resultat, ensure_ascii=False, indent=2), encoding="utf-8"
    )


# H2 — Performance nette et tests des écarts de Sharpe

def sharpe_hac(x, lag=2):
    """Delta Sharpe annualisé et SE delta-HAC. Derniers axes: temps, fonds."""
    x=np.asarray(x,dtype=float)
    n=x.shape[-2]
    mu=x.mean(axis=-2); gam=(x*x).mean(axis=-2); var=gam-mu*mu
    if np.any(var<=0): raise ValueError('Variance nulle')
    scale=np.sqrt(12*(n-1)/n)
    theta=scale*(mu[...,0]/np.sqrt(var[...,0])-mu[...,1]/np.sqrt(var[...,1]))
    g=np.stack([gam[...,0]/var[...,0]**1.5,-gam[...,1]/var[...,1]**1.5,
                -.5*mu[...,0]/var[...,0]**1.5,.5*mu[...,1]/var[...,1]**1.5],axis=-1)*scale
    v=np.concatenate([x,x*x],axis=-1)
    scores=np.sum((v-v.mean(axis=-2,keepdims=True))*g[...,None,:],axis=-1)
    longvar=np.mean(scores*scores,axis=-1)
    for k in range(1,lag+1):
        longvar+=2*(1-k/(lag+1))*np.sum(scores[...,k:]*scores[...,:-k],axis=-1)/n
    se=np.sqrt(np.maximum(longvar,0)*n/(n-4)/n)
    return theta,se

def bootstrap(x,block,reps,seed,lag=2):
    """Blocs circulaires appariés. IC bilatéral studentisé symétrique."""
    x=np.asarray(x);n=len(x);theta,se=sharpe_hac(x,lag)
    rng=np.random.default_rng(seed)
    starts=rng.integers(0,n,size=(reps,int(np.ceil(n/block))))
    idx=((starts[:,:,None]+np.arange(block))%n).reshape(reps,-1)[:,:n]
    bt,bs=sharpe_hac(x[idx],lag)
    if not np.all(np.isfinite(bs)) or np.any(bs<=0):raise ValueError('SE bootstrap invalide')
    t=(bt-theta)/bs
    q=np.quantile(np.abs(t),.95)
    p=(1+np.sum(np.abs(t)>=abs(theta/se)))/(reps+1)
    return dict(delta=float(theta),se=float(se),ci_low=float(theta-q*se),ci_high=float(theta+q*se),p=float(p),block=block,reps=reps,seed=seed)

def holm_sharpe(tests):
    order=sorted(range(len(tests)),key=lambda j:tests[j]['p'])
    last=0
    for rank,j in enumerate(order):
        last=max(last,min(1,(len(tests)-rank)*tests[j]['p']))
        tests[j]['p_holm']=float(last)

def metrics(r,rf):
    r=np.asarray(r);rf=np.asarray(rf);x=r-rf;n=len(r)
    wealth=np.cumprod(1+r);peak=np.maximum.accumulate(np.r_[1,wealth])[1:]
    downside=np.sqrt(np.mean(np.minimum(x,0)**2))
    return dict(n=n,cumulative=float(wealth[-1]-1),cagr=float(wealth[-1]**(12/n)-1),
                vol=float(np.std(r,ddof=1)*np.sqrt(12)),sharpe=float(x.mean()/np.std(x,ddof=1)*np.sqrt(12)),
                sortino=float(x.mean()/downside*np.sqrt(12)) if downside else None,
                mdd_monthly=float(np.min(wealth/peak-1)))

def calculer_h2(rows,paths,protocol):
    groups={}
    for z in rows:groups.setdefault(z['pair'],[]).append(z)
    res=[]
    for pair,rr in groups.items():
        a=np.array([z['r_a'] for z in rr]);b=np.array([z['r_b'] for z in rr]);rf=np.array([z['rf'] for z in rr])
        z=rr[0];end=rr[-1]['end'];start=z['start']
        d=dict(pair=pair,a=z['a'],b=z['b'],scope=z['scope'],start=start,end=end,n=len(rr),first_month=z['month'],last_month=rr[-1]['month'])
        for side,r in [('a',a),('b',b)]:
            m=metrics(r,rf)
            p=paths[f"{z[side]}|{start}"]
            v=np.array([q['eur'] for q in p if q['date']<=end]);w=v/v[0]
            m['mdd_daily']=float(np.min(w/np.maximum.accumulate(w)-1));m['daily_n']=len(v)
            d[side+'_metrics']=m
        diff=a-b;te=float(np.std(diff,ddof=1)*np.sqrt(12))
        d.update(delta_cagr=d['a_metrics']['cagr']-d['b_metrics']['cagr'],delta_sharpe=d['a_metrics']['sharpe']-d['b_metrics']['sharpe'],
                 tracking_error=te,information_ratio=float(diff.mean()*12/te),correlation=float(np.corrcoef(a,b)[0,1]),positive_months=int(np.sum(diff>0)))
        if z['scope'] in ['Principal','Annexe']:
            x=np.column_stack([a-rf,b-rf]);tests=[]
            for block in [protocol['bloc_principal']]+(protocol['blocs_sensibilite'] if z['scope']=='Principal' else []):
                # Same lengths use identical index draws, preserving shared time shocks.
                tests.append(bootstrap(x,block,protocol['bootstrap_repetitions'],protocol['seed']+len(x)*100+block,protocol['hac_lags']))
            d['tests']=tests
            if z['scope']=='Principal':
                d['common24']=bootstrap(x[-24:],3,protocol['bootstrap_repetitions'],protocol['seed']+2400+3,protocol['hac_lags'])
                d['common24'].update(a_sharpe=metrics(a[-24:],rf[-24:])['sharpe'],b_sharpe=metrics(b[-24:],rf[-24:])['sharpe'])
        res.append(d)
    executer_h2=[z for z in res if z['scope']=='Principal']
    for i in range(3):holm_sharpe([z['tests'][i] for z in executer_h2])
    holm_sharpe([z['common24'] for z in executer_h2])
    return res

def executer_h2(directory):
    p=Path(directory);protocol=json.loads((p/'protocole_h2.json').read_text())
    rows=list(csv.DictReader((p/'rendements_h2.csv').open()))
    for z in rows:
        for k in ['start','end','calendar_row']:z[k]=int(z[k])
        for k in ['r_a','r_b','rf']:z[k]=float(z[k])
    paths={}
    for z in csv.DictReader((p/'vl_quotidiennes_h2.csv').open()):
        z['date']=int(z['date']);z['eur']=float(z['native'])/float(z['fx']);paths.setdefault(z['path'],[]).append(z)
    results=calculer_h2(rows,paths,protocol)
    (p/'resultats_h2.json').write_text(json.dumps(results,indent=2,ensure_ascii=False))
    for z in results:
        if z['scope']=='Principal':print(z['pair'],f"Delta Sharpe {z['delta_sharpe']:.4f}, p Holm {z['tests'][0]['p_holm']:.4f}")



# H3 — Régressions factorielles et corrections de Holm

MODELS={'CAPM':['mkt'],'FF3':['mkt','smb','hml'],'Carhart':['mkt','smb','hml','mom'],'FF5':['mkt5','smb5','hml5','rmw','cma'],'FF3_EUR_FX':['mkt_eur','smb_eur','hml_eur','carry_eur'],'FF5_NA':['na_mkt','na_smb','na_hml','na_rmw','na_cma']}
def estimate(rows,model,lag=3):
    n=len(rows);names=['alpha']+MODELS[model];k=len(names)
    if n<36:raise ValueError('H3 requires at least 36 valid months')
    X=np.array([[1.]+[z[c] for c in names[1:]] for z in rows],dtype=float)
    y=np.array([z['y_eur'] if model=='FF3_EUR_FX' else z['r_usd']-z['capital']*z['na_rf'] if model=='FF5_NA' else z['r_usd']-z['capital']*z['rf5'] if model=='FF5' else z['y_usd'] for z in rows])
    times=np.array([int(z['time']) for z in rows]);assert np.all(np.diff(times)>0)
    assert np.isfinite(X).all() and np.isfinite(y).all() and np.linalg.matrix_rank(X)==k
    beta=np.linalg.lstsq(X,y,rcond=None)[0];u=y-X@beta
    bread=np.linalg.inv(X.T@X);scores=X*u[:,None]
    meat=scores.T@scores
    index={v:i for i,v in enumerate(times)}
    for ell in range(1,lag+1):
        cross=np.zeros((k,k))
        for i,tm in enumerate(times):
            j=index.get(tm-ell)
            if j is not None:cross+=np.outer(scores[i],scores[j])
        meat+=(1-ell/(lag+1))*(cross+cross.T)
    cov=bread@meat@bread*n/(n-k);cov=(cov+cov.T)/2
    se=np.sqrt(np.diag(cov));stat=beta/se;pv=2*student_t.sf(np.abs(stat),n-k);cv=student_t.ppf(.975,n-k)
    # Independent QR coefficient computation and zero-padded calendar convolution.
    q,r=np.linalg.qr(X,mode='reduced');bcheck=np.linalg.solve(r,q.T@y)
    assert np.max(np.abs(beta-bcheck))<1e-11
    expanded=np.zeros((times[-1]-times[0]+1,k));expanded[times-times[0]]=scores
    second=expanded.T@expanded
    for ell in range(1,lag+1):
        cross=expanded[ell:].T@expanded[:-ell];second+=(1-ell/(lag+1))*(cross+cross.T)
    assert np.max(np.abs(second-meat))<1e-12
    assert np.linalg.eigvalsh(cov).min()>-1e-12
    assert np.max(np.abs(X.T@u))<1e-10
    sse=float(u@u);tss=float((y-y.mean())@(y-y.mean()));r2=1-sse/tss
    standardized=(X[:,1:]-X[:,1:].mean(0))/X[:,1:].std(0)
    cond=float(np.linalg.cond(standardized));vifs=[]
    for j in range(k-1):
        xx=np.delete(standardized,j,axis=1);xx=np.c_[np.ones(n),xx];yy=standardized[:,j]
        residual=yy-xx@np.linalg.lstsq(xx,yy,rcond=None)[0];vifs.append(float((yy@yy)/(residual@residual)))
    coefficients=[dict(term=term,beta=float(beta[j]),se=float(se[j]),t=float(stat[j]),p=float(pv[j]),ci_low=float(beta[j]-cv*se[j]),ci_high=float(beta[j]+cv*se[j])) for j,term in enumerate(names)]
    result=dict(n=n,k=k,df=n-k,lag=lag,start=rows[0]['month'],end=rows[-1]['month'],first_row=int(rows[0]['sheet_row']),last_row=int(rows[-1]['sheet_row']),currency='EUR' if model=='FF3_EUR_FX' else 'USD',alpha=float(beta[0]),alpha_annual=float(beta[0]*12),alpha_se=float(se[0]),alpha_t=float(stat[0]),p=float(pv[0]),ci_low=float((beta[0]-cv*se[0])*12),ci_high=float((beta[0]+cv*se[0])*12),r2=r2,r2_adj=1-(1-r2)*(n-1)/(n-k),residual_vol=float(np.sqrt(sse/(n-k)*12)),condition=cond,max_vif=max(vifs),missing_months=int(times[-1]-times[0]+1-n),coefficients=coefficients)
    residuals=[dict(month=z['month'],y=float(y[i]),fitted=float(y[i]-u[i]),residual=float(u[i])) for i,z in enumerate(rows)]
    return result,residuals

def holm_alpha(p):
    idx=np.argsort(p);adj=np.zeros(len(p));running=0.
    for rank,i in enumerate(idx):running=max(running,(len(p)-rank)*p[i]);adj[i]=min(1.,running)
    return adj.tolist()

def executer_h3(folder):
    folder=Path(folder);protocol=json.loads((folder/'protocole_h3.json').read_text())
    rows=list(csv.DictReader((folder/'observations_h3.csv').open()))
    textcols={'series','scope','pair','side','month','member_rows'}
    for z in rows:
        for k,v in z.items():
            if k not in textcols:z[k]=float(v) if v else None
    buckets=defaultdict(list)
    for z in rows:buckets[z['series']].append(z)
    principal=protocol['principaux'];family=principal+['A_EQ8'];common={z['month'] for z in buckets['A_EQ8']}
    results=[];residuals=[]
    def add(sid,model,window='Disponible',lag=3,rr=None):
        rr=rr if rr is not None else buckets[sid];r,uu=estimate(rr,model,lag)
        key=f'{sid}|{model}|{window}|L{lag}';r.update(key=key,series=sid,model=model,window=window,scope=rr[0]['scope'],p_holm=None,family=None)
        for u in uu:u.update(key=key,series=sid,model=model,window=window,lag=lag)
        residuals.extend(uu);results.append(r);return r
    for sid in principal+['A_EQ8','A08','B02','C01','C02','C03','A02-B02','A12-B02']:
        for model in ['CAPM','FF3','Carhart','FF5']:add(sid,model)
    for sid in family:
        for lag in [0,6]:add(sid,'FF3',lag=lag)
        add(sid,'FF3','Commune 39 mois',rr=[z for z in buckets[sid] if z['month'] in common])
        add(sid,'FF3_EUR_FX','Depuis 2022',rr=[z for z in buckets[sid] if z['rf_eur'] is not None])
    for sid in ['A02','A10','A12']:add(sid,'FF5_NA')
    families=defaultdict(list)
    for r in results:
        if r['series'] in family and r['model']!='FF5_NA':fam=f"{r['model']}|{r['window']}|L{r['lag']}|9 alphas"
        elif r['scope']=='Écart A/B':fam=f"{r['model']}|A-B|2 alphas"
        elif r['model']=='FF5_NA':fam='FF5_NA|3 alphas'
        else:continue
        r['family']=fam;families[fam].append(r)
    for fam,rs in families.items():
        for r,adj in zip(rs,holm_alpha([q['p'] for q in rs])):r['p_holm']=adj
    # Models use identical samples in every four-model comparison.
    for sid in buckets:
        rs=[r for r in results if r['series']==sid and r['window']=='Disponible' and r['lag']==3 and r['model'] in ['CAPM','FF3','Carhart','FF5']]
        assert len({(r['n'],r['first_row'],r['last_row']) for r in rs})<=1
    output=dict(protocol=protocol,results=results,validation=dict(regressions=len(results),qr_matches=len(results),hac_calendar_matches=len(results),residual_orthogonality=len(results),common_n=len(common),families={k:len(v) for k,v in families.items()}))
    (folder/'resultats_h3.json').write_text(json.dumps(output,ensure_ascii=False,indent=2,allow_nan=False))
    with (folder/'synthese_h3.csv').open('w',newline='') as f:
        cols=[k for k in results[0] if k!='coefficients'];w=csv.DictWriter(f,fieldnames=cols,extrasaction='ignore');w.writeheader();w.writerows(results)
    with (folder/'coefficients_h3.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=['key','series','model','window','lag','term','beta','se','t','p','ci_low','ci_high']);w.writeheader()
        for r in results:
            for c in r['coefficients']:w.writerow({**{k:r[k] for k in ['key','series','model','window','lag']},**c})
    with (folder/'residus_h3.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(residuals[0]));w.writeheader();w.writerows(residuals)
    print(json.dumps(output['validation'],ensure_ascii=False,indent=2))
    for r in results:
        if r['model']=='FF3' and r['lag']==3 and r['window']=='Disponible':
            print(r['series'],r['n'],'alpha annual %',round(r['alpha_annual']*100,3),'p',round(r['p'],5),'Holm',round(r['p_holm'],5) if r['p_holm'] is not None else None,'R2adj',round(r['r2_adj'],3),'beta',[round(c['beta'],3) for c in r['coefficients'][1:]])
    return output



# H4 — Persistance hors estimation

def exporter_csv_h4(path,rows):
    if not rows:return
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)

def correlation(a,b):
    return float(np.corrcoef(a,b)[0,1]) if len(a)>2 and np.std(a)>0 and np.std(b)>0 else None

def statistiques_h4(z):
    n=len(z)
    if not n:return {'n':0}
    a=np.array([x['alpha'] for x in z]);s=np.array([x['specific'] for x in z]);e=s-a
    times=np.array([x['time'] for x in z]);adj=np.diff(times)==1
    mean_s=float(s.mean()*12);m0=float(np.mean(s*s));m1=float(np.mean(e*e))
    r=dict(n=n,start=z[0]['month'],end=z[-1]['month'],sequences=int(1+sum(~adj)),
      alpha_first=float(a[0]*12),alpha_last=float(a[-1]*12),alpha_median=float(np.median(a)*12),
      alpha_min=float(a.min()*12),alpha_max=float(a.max()*12),alpha_positive=float(np.mean(a>0)),
      sign_switches=int(sum(((a[:-1]>0)!=(a[1:]>0))&adj)),adjacent_comparisons=int(sum(adj)),
      specific_annual=mean_s,specific_vol=float(np.std(s,ddof=1)*np.sqrt(12)) if n>1 else None,
      error_annual=float(e.mean()*12),mse_zero=m0,mse_alpha=m1,mse_gain=float(1-m1/m0),
      rmse_zero=float(np.sqrt(m0)),rmse_alpha=float(np.sqrt(m1)),
      positive_specific=float(np.mean(s>0)),sign_accuracy=float(np.mean(np.sign(s)==np.sign(a))),
      calibration_corr=correlation(a,s))
    if z[0].get('r_b') is not None:
        ra=np.array([x['r_a'] for x in z]);rb=np.array([x['r_b'] for x in z]);rf=np.array([x['rf'] for x in z])
        r.update(corr_returns=correlation(ra,rb),corr_active=correlation(ra-rb,rb),
                 corr_specific=correlation(s,rb-rf),corr_error=correlation(e,rb-rf),
                 active_annual=float((ra-rb).mean()*12),
                 covariance_specific=float(np.cov(s,rb-rf,ddof=1)[0,1]*12))
    return r

def executer_h4(folder):
    folder=Path(folder);p=json.loads((folder/'protocole_h4.json').read_text())
    rows=list(csv.DictReader((folder/'observations_h3.csv').open()))
    textcols={'series','scope','pair','side','month','member_rows'}
    for z in rows:
        for k,v in z.items():
            if k not in textcols:z[k]=float(v) if v else None
    buckets=defaultdict(list)
    for z in rows:buckets[z['series']].append(z)
    for s in buckets:buckets[s].sort(key=lambda z:z['time'])
    jobs=[]
    for pair in p['primary_pairs']:
        a,b=pair.split('-');bd={z['time']:z for z in buckets[b]}
        rr=[z for z in buckets[a] if z['time'] in bd]
        jobs.append((pair,'Couple principal','FF3',0,rr,bd))
        for v in p['robustness']:jobs.append((pair,'Robustesse couple',v['model'],v['embargo'],rr,bd))
    for s in p['individual_stability']+p['annex']:
        jobs.append((s,'Stabilité principale' if s in p['individual_stability'] else 'Annexe','FF3',0,buckets[s],None))
    summaries=[];journal=[];exclusions=[];bykey={};checks=0
    for series,scope,model,embargo,rr,bd in jobs:
        key=f'{series}|{model}|E{embargo}';td={int(z['time']):z for z in rr};zz=[]
        for obs in rr:
            t=int(obs['time']);end=t-1-embargo;begin=end-p['train_months']+1
            if begin<min(td):continue
            missing=[x for x in range(begin,end+1) if x not in td]
            if missing:
                exclusions.append(dict(key=key,month=obs['month'],reason='Fenêtre de 36 mois non complète',missing_months=len(missing)));continue
            train=[td[x] for x in range(begin,end+1)]
            assert len(train)==36 and max(z['time'] for z in train)<t and t not in [z['time'] for z in train]
            fit,_=estimate(train,model,3)
            coef={c['term']:c['beta'] for c in fit['coefficients']}
            factors=np.array([obs[k] for k in MODELS[model]])
            beta=np.array([coef[k] for k in MODELS[model]])
            rf=obs['na_rf'] if model=='FF5_NA' else obs['rf5'] if model=='FF5' else obs['rf']
            y=obs['r_usd']-rf;s=y-float(beta@factors);a=coef['alpha'];e=s-a
            # A separate normal-equations solve verifies the prediction as well as training OLS QR checks.
            X=np.array([[1]+[q[k] for k in MODELS[model]] for q in train]);Y=np.array([q['r_usd']-(q['na_rf'] if model=='FF5_NA' else q['rf5'] if model=='FF5' else q['rf']) for q in train])
            bc=np.linalg.solve(X.T@X,X.T@Y)
            assert np.max(np.abs(bc-np.array([coef[k] for k in ['alpha']+MODELS[model]])))<1e-10
            assert abs((y-np.r_[1,factors]@bc)-e)<1e-11
            z=dict(key=key,series=series,scope=scope,model=model,embargo=embargo,month=obs['month'],time=t,
                   train_start=train[0]['month'],train_end=train[-1]['month'],train_n=36,
                   first_source_row=int(train[0]['sheet_row']),last_source_row=int(train[-1]['sheet_row']),
                   test_source_row=int(obs['sheet_row']),b_source_row=int(bd[t]['sheet_row']) if bd else None,
                   alpha=a,beta1=float(beta[0]),beta2=float(beta[1]) if len(beta)>1 else 0.,beta3=float(beta[2]) if len(beta)>2 else 0.,
                   beta4=float(beta[3]) if len(beta)>3 else 0.,beta5=float(beta[4]) if len(beta)>4 else 0.,
                   r_a=obs['r_usd'],r_b=bd[t]['r_usd'] if bd else None,rf=rf,
                   factor1=float(factors[0]),factor2=float(factors[1]) if len(factors)>1 else 0.,factor3=float(factors[2]) if len(factors)>2 else 0.,
                   factor4=float(factors[3]) if len(factors)>3 else 0.,factor5=float(factors[4]) if len(factors)>4 else 0.,
                   y=y,specific=s,error=e,loss_zero=s*s,loss_alpha=e*e,loss_gain=s*s-e*e,
                   train_source_rows=';'.join(str(int(q['sheet_row'])) for q in train))
            zz.append(z);journal.append(z);checks+=1
        assert len({z['month'] for z in zz})==len(zz)
        summary=dict(key=key,series=series,scope=scope,model=model,embargo=embargo,input_n=len(rr),**statistiques_h4(zz))
        summary['status']='Admissible' if summary['n']>=p['min_test_months'] else 'Exploratoire <12 mois'
        summaries.append(summary);bykey[key]=zz
    # Comparable embargo sensitivity on the intersection, never compare differing test periods silently.
    for pair in p['primary_pairs']:
        target={x['month'] for x in bykey[pair+'|FF3|E1']}
        zz=[x for x in bykey[pair+'|FF3|E0'] if x['month'] in target]
        summaries.append(dict(key=pair+'|FF3|E0_commun_E1',series=pair,scope='Même fenêtre que embargo',model='FF3',embargo=0,status='Admissible',input_n=55,**statistiques_h4(zz)))
    # One set of time-block draws for the two primary pairs, preserving cross-fund dependence.
    uncertainty=[]
    main=[bykey[pair+'|FF3|E0'] for pair in p['primary_pairs']]
    assert [z['month'] for z in main[0]]==[z['month'] for z in main[1]]
    n=len(main[0]);assert all(np.diff([z['time'] for z in main[0]])==1)
    for block in [3,6]:
        rng=np.random.default_rng(p['inference']['seed']+block)
        start=rng.integers(0,n-block+1,size=(p['inference']['replicates'],int(np.ceil(n/block))))
        idx=(start[:,:,None]+np.arange(block)).reshape(len(start),-1)[:,:n]
        def corrvec(a,b):
            aa=a-a.mean(1,keepdims=True);bb=b-b.mean(1,keepdims=True)
            return np.sum(aa*bb,axis=1)/np.sqrt(np.sum(aa*aa,axis=1)*np.sum(bb*bb,axis=1))
        for pair,zz in zip(p['primary_pairs'],main):
            aa=np.array([z['alpha'] for z in zz])[idx];ss=np.array([z['specific'] for z in zz])[idx];ee=ss-aa
            ra=np.array([z['r_a'] for z in zz])[idx];rb=np.array([z['r_b'] for z in zz])[idx];rf=np.array([z['rf'] for z in zz])[idx]
            values={'specific_annual':ss.mean(1)*12,'mse_gain':1-np.sum(ee*ee,1)/np.sum(ss*ss,1),
                    'corr_returns':corrvec(ra,rb),'corr_active':corrvec(ra-rb,rb),'corr_specific':corrvec(ss,rb-rf),'corr_error':corrvec(ee,rb-rf)}
            point=statistiques_h4(zz)
            for metric,dist in values.items():
                lo,hi=np.quantile(dist,[.025,.975]);assert np.isfinite(dist).all()
                uncertainty.append(dict(series=pair,model='FF3',block=block,n=n,metric=metric,estimate=point[metric],low=float(lo),high=float(hi),replicates=len(dist),seed=p['inference']['seed']+block,interval='95% ponctuel conditionnel'))
    subperiods=[]
    for pair,zz in zip(p['primary_pairs'],main):
        for year in ['2025','2026']:
            part=[z for z in zz if z['month'].startswith(year)]
            subperiods.append(dict(series=pair,year=year,**statistiques_h4(part)))
    result={'protocol':p['version'],'summaries':summaries,'uncertainty':uncertainty,'subperiods':subperiods,
            'validation':{'rolling_estimates':checks,'qr_and_normal_equations_checked':checks,'no_target_in_training':True,'no_duplicate_test_month':True,'consecutive_training_months':36,'same_bootstrap_indices_for_pairs':True,'bootstrap_refits_training':False,'forecast_is_conditional_attribution_not_total_return':True},
            'journal':journal,'exclusions':exclusions}
    (folder/'resultats_h4.json').write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    exporter_csv_h4(folder/'synthese_h4.csv',summaries);exporter_csv_h4(folder/'journal_h4.csv',journal)
    exporter_csv_h4(folder/'incertitude_h4.csv',uncertainty);exporter_csv_h4(folder/'sous_periodes_h4.csv',subperiods)
    exporter_csv_h4(folder/'exclusions_h4.csv',exclusions)
    print(json.dumps({'validation':result['validation'],'primary':[z for z in summaries if z['scope']=='Couple principal'],'stability':[{k:z.get(k) for k in ['series','n','start','end','sequences','specific_annual','mse_gain','status']} for z in summaries if z['scope']=='Stabilité principale']},ensure_ascii=False,indent=2))



# H5 — Allocation active–passive

def exporter_csv_h5(path,rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for z in rows for k in z)));w.writeheader();w.writerows(rows)

def choose(a,b,rf,grid,tol):
    # Time is last axis. Used identically for original and bootstrap samples.
    excess=b[...,None,:]+grid[:,None]*(a-b)[...,None,:]-rf[...,None,:]
    sd=excess.std(axis=-1,ddof=1)
    if np.any(sd<=0):raise ValueError('Training variance not positive')
    sh=np.sqrt(12)*excess.mean(axis=-1)/sd
    idx=np.argmax(sh>=sh.max(axis=-1,keepdims=True)-tol,axis=-1)
    return grid[idx],sh

def conditional_test(x,block,reps,seed,lag):
    if np.max(np.abs(x[:,0]-x[:,1]))<=1e-14:
        return dict(delta=0.,ci_low=None,ci_high=None,p=1.,status='Identique au passif : test non estimable',invalid_replicates=reps,block=block)
    theta,se=sharpe_hac(x,lag);n=len(x);rng=np.random.default_rng(seed)
    starts=rng.integers(0,n,size=(reps,int(np.ceil(n/block))))
    idx=((starts[:,:,None]+np.arange(block))%n).reshape(reps,-1)[:,:n]
    bt,bs=sharpe_hac(x[idx],lag);valid=np.isfinite(bs)&(bs>1e-13)
    if not np.all(valid) or se<=1e-13:
        return dict(delta=float(theta),ci_low=None,ci_high=None,p=1.,status='Studentisation dégénérée : test non estimable',invalid_replicates=int((~valid).sum()),block=block)
    tt=(bt-theta)/bs;crit=np.quantile(np.abs(tt),.95)
    return dict(delta=float(theta),ci_low=float(theta-crit*se),ci_high=float(theta+crit*se),p=float((1+(np.abs(tt)>=abs(theta/se)).sum())/(reps+1)),status='Exploratoire conditionnel',invalid_replicates=0,block=block)

def calculer_h5(rows,p):
    series={s:sorted([z for z in rows if z['series']==s],key=lambda z:z['month']) for s in ['A02','A12','B02','C02']}
    months=[z['month'] for z in series['A02']];n=len(months);grid=np.array(p['grid']);train=p['train_months'];lag=p['lag_main'];tol=p['tie_tolerance']
    values={s:np.array([z['r_eur'] for z in rr]) for s,rr in series.items()};rf=np.array([z['rf_eur'] for z in series['A02']])
    assert n==55 and all([z['month'] for z in rr]==months for rr in series.values())
    journal=[];summaries=[];decisions=[];subperiods=[];uncertainty=[];ranges={};tests=[]
    def build(pair,variant,skip,fixed=None,minimum=None,scope='Principal'):
        a,b=pair.split('-');starts=list(range(train+skip,n));starts=[t for t in starts if minimum is None or months[t]>=minimum]
        targets=[];scores=[]
        for t in starts:
            st=t-skip-train;en=t-skip
            w,sh=choose(values[a][st:en],values[b][st:en],rf[st:en],grid,tol)
            targets.append(float(w) if fixed is None else fixed);scores.append(sh)
        key=pair+'|'+variant;js=[];wealth=1.;peak=1.;previous=0.
        for i,(t,w,sh) in enumerate(zip(starts,targets,scores)):
            st=t-skip-train;en=t-skip;ra=values[a][t];rb=values[b][t];ret=w*ra+(1-w)*rb
            wealth*=1+ret;peak=max(peak,wealth);drift=w*(1+ra)/(1+ret)
            q=dict(key=key,pair=pair,variant=variant,scope=scope,lag=skip,month=months[t],month_date=series[a][t]['month_date'],start=series[a][t]['start'],end=series[a][t]['end'],
              train_start=months[st],train_end=months[en-1],train_n=train,weight=w,weight_before=previous,turnover=abs(w-previous),turnover_initial=abs(w-previous) if i==0 else 0.,turnover_recurrent=abs(w-previous) if i else 0.,weight_end=float(drift),
              r_a=float(ra),r_b=float(rb),rf=float(rf[t]),r_p=float(ret),excess=float(ret-rf[t]),excess_b=float(rb-rf[t]),downside_sq=float(min(ret-rf[t],0)**2),growth=1+float(ret),wealth=float(wealth),peak=float(peak),drawdown=float(wealth/peak-1),
              row_a=series[a][t]['sheet_row'],row_b=series[b][t]['sheet_row'],train_first_a=series[a][st]['sheet_row'],train_last_a=series[a][en-1]['sheet_row'],train_first_b=series[b][st]['sheet_row'],train_last_b=series[b][en-1]['sheet_row'])
            previous=drift;js.append(q);journal.append(q)
            if fixed is None:
                for weight,score in zip(grid,sh):decisions.append(dict(key=key,month=months[t],train_start=months[st],train_end=months[en-1],weight=float(weight),train_sharpe=float(score),selected=bool(abs(weight-w)<1e-12)))
        rp=np.array([q['r_p'] for q in js]);rrf=rf[starts];bm=metrics(values[b][starts],rrf);met=metrics(rp,rrf)
        summary=dict(key=key,pair=pair,variant=variant,scope=scope,lag=skip,start=months[starts[0]],end=months[starts[-1]],**met,
          delta_sharpe=met['sharpe']-bm['sharpe'],delta_cagr=met['cagr']-bm['cagr'],delta_sortino=met['sortino']-bm['sortino'],delta_vol=met['vol']-bm['vol'],delta_mdd=met['mdd_monthly']-bm['mdd_monthly'],
          weight_mean=float(np.mean(targets)),weight_min=min(targets),weight_max=max(targets),months_active=sum(w>0 for w in targets),weight_changes=int(np.sum(np.abs(np.diff(targets))>1e-12)),
          turnover_initial=js[0]['turnover_initial'],turnover_recurrent=sum(q['turnover_recurrent'] for q in js),turnover_annual=sum(q['turnover_recurrent'] for q in js)*12/len(js))
        summaries.append(summary);ranges[key]=js
        if variant=='Dynamique D1' and scope=='Principal':
            for block in p['uncertainty']['blocks']:
                bt=conditional_test(np.c_[rp-rrf,values[b][starts]-rrf],block,p['uncertainty']['replicates'],p['uncertainty']['seed']+1800+block,p['uncertainty']['hac_lags'])
                bt.update(pair=pair,key=key,kind='Conditionnel studentisé',n=len(js),reps=p['uncertainty']['replicates']);tests.append(bt)
            for year in ['2025','2026']:
                jj=[q for q in js if q['month'].startswith(year)];m=metrics([q['r_p'] for q in jj],[q['rf'] for q in jj]);mb=metrics([q['r_b'] for q in jj],[q['rf'] for q in jj])
                subperiods.append(dict(pair=pair,year=year,n=len(jj),cumulative=m['cumulative'],cumulative_b=mb['cumulative'],sharpe=m['sharpe'],sharpe_b=mb['sharpe'],delta_sharpe=m['sharpe']-mb['sharpe'],weight_mean=float(np.mean([q['weight'] for q in jj]))))
    for pair in p['pairs']:
        for w in grid:build(pair,'Fixe '+str(round(100*w))+' %',lag,float(w))
        build(pair,'Dynamique D1',lag)
        build(pair,'Dynamique D0',0,scope='Sensibilité délai')
        build(pair,'D0 commun',0,minimum=months[train+lag],scope='Sensibilité délai')
    for pair in p['conventional_robustness']:
        build(pair,'Fixe 0 %',lag,0.,scope='Conventionnel')
        build(pair,'Dynamique D1',lag,scope='Conventionnel')
    for block in p['uncertainty']['blocks']:holm_sharpe([z for z in tests if z['block']==block])
    # Common-time bootstrap of the entire training/optimization/test chain.
    reps=p['uncertainty']['replicates'];ds=np.column_stack([values[s] for s in ['A02','A12','B02','C02']]+[rf])
    for block in p['uncertainty']['blocks']:
        seed=p['uncertainty']['seed']+5500+block;rng=np.random.default_rng(seed)
        start=rng.integers(0,n,size=(reps,int(np.ceil(n/block))))
        ix=((start[:,:,None]+np.arange(block))%n).reshape(reps,-1)[:,:n];sample=ds[ix]
        for ac,pair in enumerate(p['pairs']):
            rps=[];b=sample[:,:,2];rfs=sample[:,:,4];a=sample[:,:,ac]
            for t in range(train+lag,n):
                st=t-lag-train;en=t-lag;w,_=choose(a[:,st:en],b[:,st:en],rfs[:,st:en],grid,tol)
                rps.append(w*a[:,t]+(1-w)*b[:,t])
            xp=np.stack(rps,axis=1)-rfs[:,train+lag:];xb=b[:,train+lag:]-rfs[:,train+lag:]
            delta=np.sqrt(12)*(xp.mean(1)/xp.std(1,ddof=1)-xb.mean(1)/xb.std(1,ddof=1))
            assert np.all(np.isfinite(delta));lo,hi=np.quantile(delta,[.025,.975])
            point=next(z['delta_sharpe'] for z in summaries if z['key']==pair+'|Dynamique D1')
            uncertainty.append(dict(pair=pair,block=block,n=18,reps=reps,seed=seed,estimate=point,low=float(lo),high=float(hi),kind='Chaîne réestimée : plage descriptive'))
    # No-leakage test: a changed test/future return cannot change that decision.
    for pair in p['pairs']:
        a,b=pair.split('-')
        for t in range(train+lag,n):
            copy_a=values[a].copy();copy_a[t:]+=10
            w,_=choose(copy_a[t-lag-train:t-lag],values[b][t-lag-train:t-lag],rf[t-lag-train:t-lag],grid,tol)
            assert float(w)==ranges[pair+'|Dynamique D1'][t-train-lag]['weight']
    assert float(choose(values['B02'][:36],values['B02'][:36],rf[:36],grid,tol)[0])==0
    assert all(0<=q['weight']<=.5 and abs(q['r_p']-(q['weight']*q['r_a']+(1-q['weight'])*q['r_b']))<1e-14 for q in journal)
    return dict(summaries=summaries,journal=journal,decisions=decisions,conditional_tests=tests,full_chain=uncertainty,subperiods=subperiods,
      validation={'calendar_months':n,'main_test_months':18,'lookahead_mutations_passed':36,'tie_smallest_weight_passed':True,'long_only_cap_passed':True,'source_rows':len(rows),'unique_month_per_strategy':all(len({q['month'] for q in rr})==len(rr) for rr in ranges.values())})

def executer_h5(directory):
    path=Path(directory);p=json.loads((path/'protocole_h5.json').read_text());rows=list(csv.DictReader((path/'observations_h5.csv').open()))
    for z in rows:
        for k in z:
            if k not in ['series','month']:z[k]=float(z[k]) if k in ['r_eur','rf_eur'] else int(z[k])
    results=calculer_h5(rows,p)
    (path/'resultats_h5.json').write_text(json.dumps(results,ensure_ascii=False,indent=2)+'\n')
    for k,filename in [('summaries','synthese_h5'),('journal','journal_h5'),('decisions','grille_optimisation_h5'),('conditional_tests','tests_conditionnels_h5'),('full_chain','bootstrap_chaine_h5'),('subperiods','sous_periodes_h5')]:exporter_csv_h5(path/(filename+'.csv'),results[k])
    print(json.dumps({'validation':results['validation'],'principal':[z for z in results['summaries'] if z['variant']=='Dynamique D1' and z['scope']=='Principal'],'tests':results['conditional_tests'],'full_chain':results['full_chain']},ensure_ascii=False,indent=2))



# H6 — Coûts de réallocation

def cost_fraction(w,a,ca,cb):
    assert 0<=w<=1 and 0<=a<=1 and 0<=ca<1 and 0<=cb<1
    sign=1 if w>a else -1 if w<a else 0
    return (ca+cb)*abs(w-a)/(1+sign*(ca*w-cb*(1-w)))

def simulate(rows,ca,cb,initial=True,details=False):
    wealth=1.;peak=1.;fees_total=0.;fees_initial=0.;journal=[];returns=[];ks=[];trades=0.
    for i,z in enumerate(rows):
        w=z['weight'];a=z['weight_before']
        charge=initial or i>0
        k=cost_fraction(w,a,ca,cb) if charge else 0.
        da=w*(1-k)-a;db=(1-w)*(1-k)-(1-a)
        assert abs(da+db+k)<2e-15
        if charge:assert abs(k-(ca*abs(da)+cb*abs(db)))<2e-15
        fee=wealth*k;fees_total+=fee
        if i==0:fees_initial=fee
        rp=(1-k)*(1+z['r_p'])-1;returns.append(rp);ks.append(k)
        wealth*=(1+rp);peak=max(peak,wealth);trades+=abs(da)+abs(db)
        journal.append(dict(key=z['key'],pair=z['pair'],variant=z['variant'],scope=z['scope'],month=z['month'],month_date=z['month_date'],
            source_row=z['source_row'],initial=int(i==0),charge_initial=int(initial),ca=ca,cb=cb,weight=w,weight_before=a,
            turnover=z['turnover'],r_h5=z['r_p'],r_b=z['r_b'],rf=z['rf'],cost_fraction=k,trade_a=da,trade_b=db,
            r_net=rp,excess=rp-z['rf'],excess_b=z['r_b']-z['rf'],downside_sq=min(rp-z['rf'],0.)**2,
            growth=1+rp,wealth=wealth,peak=peak,drawdown=wealth/peak-1,cost_cash=fee,cost_cash_initial=fee if i==0 else 0.,
            cost_cash_recurrent=fee if i>0 else 0.,total_traded=abs(da)+abs(db)))
    rf=[z['rf'] for z in rows];m=metrics(returns,rf);b=metrics([z['r_b'] for z in rows],rf);base=metrics([z['r_p'] for z in rows],rf)
    m.update(key=rows[0]['key'],pair=rows[0]['pair'],variant=rows[0]['variant'],scope=rows[0]['scope'],ca_bps=ca*1e4,cb_bps=cb*1e4,charge_initial=initial,
        first_month=rows[0]['month'],last_month=rows[-1]['month'],delta_sharpe=m['sharpe']-b['sharpe'],delta_cagr=m['cagr']-b['cagr'],
        delta_cumulative=m['cumulative']-b['cumulative'],cumulative_passive=b['cumulative'],sharpe_passive=b['sharpe'],
        cagr_erosion=base['cagr']-m['cagr'],wealth_loss=base['cumulative']-m['cumulative'],cost_cash=fees_total,
        cost_initial=fees_initial,cost_recurrent=fees_total-fees_initial,total_traded=trades,
        turnover_initial=rows[0]['turnover'],turnover_recurrent=sum(z['turnover'] for z in rows[1:]),
        turnover_annual=sum(z['turnover'] for z in rows[1:])*12/len(rows),weight_mean=float(np.mean([z['weight'] for z in rows])),
        required_annual_uplift=((1+base['cumulative'])/(1+m['cumulative']))**(12/len(rows))-1,
        cash_initial_euros=fees_initial*10000,cash_recurrent_euros=(fees_total-fees_initial)*10000)
    return (m,journal) if details else m

def root(func,lo,hi):
    flo=func(lo);fhi=func(hi)
    assert flo>=0 and fhi<=0,(flo,fhi)
    for _ in range(65):
        mid=(lo+hi)/2
        if func(mid)>0:lo=mid
        else:hi=mid
    return (lo+hi)/2

def threshold(rows,initial):
    base=simulate(rows,0,0,initial);out=dict(key=rows[0]['key'],pair=rows[0]['pair'],variant=rows[0]['variant'],charge_initial=initial,n=len(rows),
        gain_cumulative_0=base['delta_cumulative'],gain_sharpe_0=base['delta_sharpe'],search_upper_bps=1000)
    for metric in ['cumulative','sharpe']:
        field='delta_'+metric;f=lambda c:simulate(rows,c,c,initial)[field]
        if base[field]<=1e-12:
            status='Gain initial nul' if abs(base[field])<=1e-12 else 'Gain initial négatif'
            value=None
        else:
            # First sign change on a dense deterministic grid; Sharpe need not be monotone in general.
            grid=np.linspace(0,.1,501);last=0.;value=None;status='Non atteint à 1000 pb'
            for c in grid[1:]:
                if f(c)<=0:value=root(f,last,float(c))*1e4;status='Seuil conditionnel';break
                last=float(c)
        out['threshold_'+metric+'_bps']=value;out['status_'+metric]=status
    out['annual_cost_budget']=1-((1+base['cumulative_passive'])/(1+base['cumulative']))**(12/len(rows)) if base['delta_cumulative']>1e-12 else None
    return out

def exporter_csv_h6(path,rows):
    if not rows:return
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def calculer_h6(rows,protocol):
    groups={}
    for z in rows:groups.setdefault(z['key'],[]).append(z)
    summaries=[];journal=[];thresholds=[]
    def add(rr,a,b,initial,scenario,kind):
        m,j=simulate(rr,a/1e4,b/1e4,initial,True)
        rid=f"{rr[0]['key']}|{scenario}"
        m.update(run_id=rid,scenario=scenario,scenario_kind=kind)
        for z in j:z.update(run_id=rid,scenario=scenario,scenario_kind=kind)
        summaries.append(m);journal.extend(j)
    for key,rr in groups.items():
        for cost in protocol['symmetric_bps']:add(rr,cost,cost,True,f'S{cost:03d}','Symétrique')
        if key in protocol['primary']:
            for a,b in protocol['asymmetric_bps']:add(rr,a,b,True,f'A{a:03d}_B{b:03d}','Asymétrique')
            for cost in protocol['symmetric_bps']:add(rr,cost,cost,False,f'R{cost:03d}','Récurrent seul')
        if rr[0]['scope'] in ['Principal','Conventionnel']:
            thresholds.append(threshold(rr,True))
        if key in protocol['primary']:thresholds.append(threshold(rr,False))
    return dict(summaries=summaries,journal=journal,thresholds=thresholds)

def executer_h6(directory):
    p=Path(directory);protocol=json.loads((p/'protocole_h6.json').read_text());rows=list(csv.DictReader((p/'observations_h6.csv').open()))
    numeric=['month_date','source_row','weight','weight_before','r_a','r_b','rf','r_p','turnover']
    for z in rows:
        for k in numeric:z[k]=float(z[k])
        z['source_row']=int(z['source_row'])
    res=calculer_h6(rows,protocol)
    (p/'resultats_h6.json').write_text(json.dumps(res,ensure_ascii=False,indent=2)+'\n')
    for k,f in [('summaries','synthese_h6.csv'),('journal','journal_h6.csv'),('thresholds','seuils_h6.csv')]:exporter_csv_h6(p/f,res[k])
    print(json.dumps({'scenarios':len(res['summaries']),'journal':len(res['journal']),'thresholds':len(res['thresholds'])}))


# Lancement sur les entrées privées de l'étude

ENTREES = {
    "H2": ("rendements_h2.csv", "vl_quotidiennes_h2.csv"),
    "H3": ("observations_h3.csv",),
    "H4": ("observations_h3.csv",),
    "H5": ("observations_h5.csv",),
    "H6": ("observations_h6.csv",),
}
CALCULS = {
    "H2": executer_h2, "H3": executer_h3, "H4": executer_h4,
    "H5": executer_h5, "H6": executer_h6,
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("hypothese", choices=("H1", *ENTREES))
    parser.add_argument("--classeur", type=Path, help="Classeur v7 pour H1")
    parser.add_argument("--archives", type=Path, help="Dossier contenant les ZIP d’origine pour H2 à H6")
    parser.add_argument("--sortie", type=Path, required=True, help="Nouveau dossier pour les résultats")
    args = parser.parse_args()
    h = args.hypothese
    if h == "H1":
        if args.classeur is None or not args.classeur.is_file():
            parser.error("H1 exige --classeur avec le chemin du classeur v7.")
    else:
        if args.archives is None:
            parser.error(f"{h} exige --archives avec le dossier des ZIP de reproduction.")
        nom_archive = "Reproduction_" + h
        fichier_zip = args.archives / (nom_archive + ".zip")
        if not fichier_zip.is_file():
            parser.error(f"Archive introuvable : {fichier_zip}")

    sortie = args.sortie.resolve()
    if sortie.exists():
        parser.error(f"Le dossier de sortie existe déjà : {sortie}")
    sortie.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=sortie.parent) as temp:
        calcul = Path(temp) / "calcul"
        calcul.mkdir()
        if h == "H1":
            executer_h1(args.classeur, calcul)
        else:
            protocole = "protocole_" + h.lower() + ".json"
            with ZipFile(fichier_zip) as archive:
                for nom in (*ENTREES[h], protocole):
                    with archive.open(nom_archive + "/" + nom) as entree, (calcul / nom).open("wb") as cible:
                        shutil.copyfileobj(entree, cible)
            CALCULS[h](calcul)
            for nom in ENTREES[h]:
                (calcul / nom).unlink()
        calcul.rename(sortie)
    print(f"{h} : résultats enregistrés dans {sortie}")


if __name__ == "__main__":
    main()
