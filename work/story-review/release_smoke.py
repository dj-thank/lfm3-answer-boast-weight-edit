"""Drive the delivered Windows launcher and match its raw generated token hashes to evaluation."""

import argparse
import os
import subprocess
import time
from common import HERE, read, sha, write


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('trial');parser.add_argument('package')
    a=parser.parse_args()
    root=HERE/a.trial
    folder=HERE.parent.parent/'outputs'/a.package
    target=root/'launcher-generated.json'
    if target.exists():raise FileExistsError(target)
    status=root/'launcher-check.json'
    state=dict(phase='launching',started=time.time(),pid=os.getpid(),package=str(folder))
    write(status,state)
    try:
        gold={r['id']:r for r in read(root/'old-rows.json')}
        conversations=[['G02'],['F1'],['T1','T2']]
        labels=[i for c in conversations for i in c]
        lines=[s for c in conversations for s in [*(gold[i]['question'] for i in c),'/reset']]+['/exit']
        with (root/'launcher.stdout').open('w',encoding='utf-8') as out,(root/'launcher.stderr').open('w',encoding='utf-8') as err:
            proc=subprocess.run(['pwsh','-NoLogo','-NoProfile','-File',str(folder/'chat.ps1'),'-Device','cuda','-Receipt',str(target)],
                cwd=folder,input='\n'.join(lines)+'\n',encoding='utf-8',errors='strict',stdout=out,stderr=err,
                creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0),check=False)
        if proc.returncode:raise RuntimeError(f'Launcher failed with exit code {proc.returncode}')
        result=read(target)
        checks=[]
        if len(result['records'])!=len(labels) or result['device']!='cuda':raise ValueError('Incomplete GPU run')
        pos=0
        for conversation in conversations:
            history=[]
            for label in conversation:
                g,r=gold[label],result['records'][pos];pos+=1
                prompt=history+[dict(role='user',content=g['question'])]
                same=prompt==r['messages'] and r['response']==(g['response'] or None) and r['token_ids_sha256']==g['token_sha256']
                checks.append(dict(id=label,valid=r['valid'],identical=same,generated_tokens=r['generated_tokens'],token_sha256=r['token_ids_sha256']))
                if r['valid']:history=prompt+[dict(role='assistant',content=r['response'])]
        if not all(c['identical'] for c in checks):raise ValueError(f'Unexpected output difference: {checks}')
        state.update(phase='complete',checks=checks,device=result['device'],native_sha256=sha(folder/'native.safetensors'),finished=time.time())
        write(status,state)
    except BaseException as error:
        state.update(phase='error',error=repr(error),finished=time.time());write(status,state);raise


if __name__=='__main__':main()
