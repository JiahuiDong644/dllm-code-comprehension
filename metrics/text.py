"""BLEU and ROUGE-L conventions for the released short-task observations."""
import collections
import functools
import math
import re
import sys
from rouge import Rouge

BAD = {'GENERATION_ERROR', 'GENERATION_TIMEOUT', 'GENERATION_FAILED', 'API_ERROR'}
# rouge 1.0.1 reconstructs its LCS recursively for long outputs.
sys.setrecursionlimit(max(20000,sys.getrecursionlimit()))
ROUGE = Rouge(metrics=['rouge-l'])
CAMEL = re.compile(r'(?<=[a-z])[A-Z]|(?<!^)[A-Z](?=[a-z])')

def normalize(s):
    return ' '.join(CAMEL.sub(r' \g<0>', w).lower() if len(w)>1 and w!=w.lower() and
                    w!=w.upper() and '_' not in w else w for w in s.split())

def ngrams(s,n):
    return collections.Counter(s[i:i+n] for i in range(len(s)-n+1))

@functools.lru_cache(maxsize=1900)
def refcounts(ref):
    return [ngrams(ref,n) for n in range(1,5)]

def lcs_f1(a,b):
    a,b = a.split(),b.split()
    dp=[0]*(len(a)+1)
    for w in b:
        last=0
        for i,t in enumerate(a,1):
            old=dp[i]
            dp[i]=last+1 if w==t else max(dp[i],dp[i-1])
            last=old
    return 2*dp[-1]/(len(a)+len(b))

@functools.lru_cache(maxsize=32000)
def score(task, rawref, rawgen):
    if not rawgen or rawgen in BAD:
        return 0.0,0.0
    a,b=normalize(rawref),normalize(rawgen)
    if not a or not b:
        return 0.0,0.0
    # Character BLEU-4: NLTK method0 convention for missing high-order matches.
    ps=[sum((ref & ngrams(b,n)).values()) / max(1,len(b)-n+1)
        for n,ref in enumerate(refcounts(a),1)]
    bleu=math.exp(min(0,1-len(a)/len(b))+sum(math.log(p or sys.float_info.min)
                                           for p in ps)/4) if ps[0] else 0.0
    if task=='CS':
        try:
            rl=ROUGE.get_scores(b,a,avg=True)['rouge-l']['f']
        except ValueError:
            rl=0.0
    else:
        rl=lcs_f1(a,b)
    return bleu*100,rl*100
