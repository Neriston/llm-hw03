"""Ask for another complete answer when the API documents enumerated values."""
import re
from task import refine

UNITS = {'km':'kilometer','mi':'mile','ft':'foot','yd':'yard','cm':'centimeter',
         'mm':'millimeter','kg':'kilogram','lb':'pound','oz':'ounce','m':'meter',
         'f':'fahrenheit','c':'celsius','k':'kelvin','s':'second','h':'hour'}


def choices(spec):
    desc=spec.get('description') or ''
    values=re.findall(r"""['"]([a-zA-Z0-9._-]{1,25})['"]""",desc)
    return list(dict.fromkeys(values)) if len(set(values))>=2 else []


def fields(row,calls):
    names={c['name'] for c in calls}
    for t in row['tools']:
        if t['name'] not in names:
            continue
        for k,spec in t['parameters'].items():
            options=choices(spec)
            if options or ('default' in row['query'].lower() and spec.get('default') not in ('',None)):
                yield t,k,spec,options


def option_prompt(tok,row,calls,index):
    from retrieval import focused_prompt
    docs=list(fields(row,calls))
    if not docs:
        return None
    tools=[]
    for t in row['tools']:
        notes=[]
        for tool,k,spec,options in docs:
            if tool is t:
                notes.append(k+': '+spec['description'][:220])
        tools.append(dict(t,description=t['description']+'\n'+'\n'.join(notes)) if notes else t)
    return focused_prompt(tok,dict(query=row['query'],tools=tools),calls,index,'narrow')


def support(row,calls):
    """Treat option evidence as a preference, never as a replacement argument."""
    score=0
    q=row['query'].casefold()
    words=set(re.findall(r'[a-z]+',q))
    for t,k,spec,options in fields(row,calls):
        for c in calls:
            if c['name']!=t['name'] or k not in c.get('arguments',{}):
                continue
            value=str(c['arguments'][k])
            if options:
                if value not in options:
                    score-=1
                else:
                    word=value.casefold()
                    expanded=UNITS.get(word,word) if 'unit' in k.lower() else word
                    if expanded in words or expanded+'s' in words or (len(word)>3 and word.rstrip('s') in words):
                        score+=1
                    match=re.search(r"""['"]"""+re.escape(value)+r"""['"]\s+for\s+(\w+)""",spec['description'])
                    if match and match[1].casefold() in words:
                        score+=1
            if 'default' in words and set(k.lower().split('_')) & words:
                score-=1 if str(spec.get('default'))==value else 2
    return score


def select(row,first,other,usage):
    other=refine(first,other)
    if first==other or not first:
        return first
    if support(row,other)>support(row,first) and usage.quality(row,other)[:2]>=usage.quality(row,first)[:2]:
        return other
    return first
