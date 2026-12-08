import json, sys
sealed=json.load(open('bench/gw-breadcrumb-1/sealed-protocol.json'))
T={t['code']:t for t in sealed['targets']}
P={r['code']:len(r['token_ids']) for r in sealed['regions']}
out={}
for line in open('output/gw-breadcrumb-1/transplant/attempt-01/outcomes.jsonl'):
    r=json.loads(line); out[r['code']]=r
rows=[json.loads(l) for l in open(sys.argv[1])]
role={'T-in':'b','K-in':'c','T-0':'b','K-0':'c'}
fails=[]
for s in rows:
    t=T[s['code']]; cell=out[s['code']]['layers'][str(s['layer'])][s['arm']]
    key=f"{s['layer']}|{s['site']}"
    checks={
     'donor': s['donor']==t[role[s['arm']]]==cell['donor'],
     'injected=sealed': s['injected_sha256']==t['donor_carrier_sha256'][role[s['arm']]][key]==cell['donor_carrier_sha256'],
     'landed bit-equal': s['carrier_at_address_sha256']==s['injected_sha256'],
     'one write': s['writes_at_address']==1,
     'one firing at address': len(s['firings'])==1 and s['firings'][0]['layer']==s['layer'] and s['firings'][0]['position']==s['position'] and s['firings'][0]['kind']=='Replace',
     'position': s['position']==P[s['code']]-1+(2 if s['site']=='in' else 0),
     'answer position': s['answer_position']-s['prompt_tokens']+1==cell['forced_tokens'],
     'next token': s['next']==cell['next'],
     'logit hash': s['next_logit_sha256']==cell['next_logit_sha256'],
    }
    bad=[k for k,v in checks.items() if not v]
    if bad: fails.append((s['code'],s['arm'],s['layer'],bad))
print('targets:',sorted({s['code'] for s in rows}),'rows:',len(rows),'checks per row:',len(checks))
print('failures:',fails if fails else 'none')
