#!/usr/bin/env python3
"""Post-calibration laser verification: d5 ladder z60 -> 45 -> 35 -> 28 -> 22.4."""
import importlib.util, json, sys, time, subprocess
from pathlib import Path
import cv2, numpy as np
ROOT = Path('/home/brian/robot-arm-sim')
sys.path[:0] = [str(ROOT), str(ROOT/'live'), str(ROOT/'tools')]
CONSOLE='http://127.0.0.1:8081'
OUT=ROOT/'reports/task59_aim_verify_20261216.json'
FD=ROOT/'reports/task59_aim_verify_20261216_frames'
spec=importlib.util.spec_from_file_location('t50', ROOT/'tools/task50_irl_20261208.py')
t50=importlib.util.module_from_spec(spec); spec.loader.exec_module(t50); t50.CONSOLE=CONSOLE
from chess_sim import fiducials
K=np.array([[float(t50.CAL['intrinsics'][0]),0,float(t50.CAL['intrinsics'][2])],[0,float(t50.CAL['intrinsics'][1]),float(t50.CAL['intrinsics'][3])],[0,0,1]],float)
DIST=np.asarray(t50.CAL['distortion'],float)
def st():
    s=t50.http_get(CONSOLE+'/state'); b=s.get('bridge') or {}; return b,(b.get('joints') or {}),t50.http_get(CONSOLE+'/pose')
def cluster(rect):
    c=cv2.cvtColor(rect,cv2.COLOR_BGR2RGB).astype(np.int16); R,G,B=c[:,:,0],c[:,:,1],c[:,:,2]
    m=((R-G)>45)&(G<150)&((B>G*0.9)|((R-G)>60))
    n,lab,stt,ce=cv2.connectedComponentsWithStats(m.astype(np.uint8),8)
    bl=[(int(stt[i][4]),float(ce[i][0]),float(ce[i][1]),i) for i in range(1,n) if stt[i][4]>=4]
    par=list(range(len(bl)))
    def f(a):
        while par[a]!=a: par[a]=par[par[a]]; a=par[a]
        return a
    for i in range(len(bl)):
        for j in range(i+1,len(bl)):
            if (bl[i][1]-bl[j][1])**2+(bl[i][2]-bl[j][2])**2<55**2: par[f(i)]=f(j)
    g={}
    for i,b in enumerate(bl): g.setdefault(f(i),[]).append(b)
    best=None
    for gg in g.values():
        sel=np.isin(lab,[b[3] for b in gg]); ys,xs=np.where(sel)
        if best is None or sel.sum()>best[0]: best=(int(sel.sum()),float(xs.mean()),float(ys.mean()))
    return best
def hmgs(dets):
    obj=[];img=[]
    for dd in dets: obj.append(np.asarray(t50.BOARD.layout.corners_mm(dd.marker_id),float)); img.append(np.asarray(dd.corners,float))
    return cv2.findHomography(np.vstack(obj).astype(float),np.vstack(img).astype(float),0)[0] if dets else None
def p2b(H,px):
    v=np.linalg.inv(H)@np.array([px[0],px[1],1.0]); return v[:2]/v[2]
def measure(tag):
    rgb,_=t50.capture(); rect=cv2.undistort(cv2.cvtColor(np.asarray(rgb),cv2.COLOR_RGB2BGR),K,DIST)
    dets=fiducials.detect_markers(cv2.cvtColor(rect,cv2.COLOR_BGR2RGB)); H=hmgs(dets)
    ap=t50.http_get(CONSOLE+'/aim-point'); b,j,pose=st(); cl=cluster(rect)
    e={'tag':tag,'ts':time.strftime('%H:%M:%S'),'ids':sorted(int(d.marker_id) for d in dets),'pose':pose,
       'aim':{k:ap.get(k) for k in ('ok','aim_pixel','aim_board_mm','aim_ray','seed_source','frame_age_s','square','aim_world_mm')},
       'laser':None if cl is None else {'area':cl[0],'px':[cl[1],cl[2]]}}
    if cl and H is not None and ap.get('aim_pixel'):
        lb=p2b(H,(cl[1],cl[2])); ab=p2b(H,ap['aim_pixel']); err=ab-lb
        e['laser']['board_mm']=[float(lb[0]),float(lb[1])]
        e['aim_px_board_mm']=[float(ab[0]),float(ab[1])]
        e['err_mm']=[float(err[0]),float(err[1])]; e['err_norm']=float(np.linalg.norm(err))
    FD.mkdir(parents=True,exist_ok=True); cv2.imwrite(str(FD/f'{tag}.png'), rect)
    data=json.loads(OUT.read_text()) if OUT.exists() else {'schema':'task59-aim-verify/1','entries':[]}
    data['entries'].append(e); OUT.write_text(json.dumps(data,indent=1)+'\n')
    print(f"[{tag}] ids={e['ids']} aim_px={ap.get('aim_pixel')} aim_ray={ap.get('aim_ray')} laser={'%.1f,%.1f'%(cl[1],cl[2]) if cl else None} err={e.get('err_mm')} |{e.get('err_norm',0):.2f}|mm tip={pose.get('tip_mm')}", flush=True)
def move(body,label,minz=20.0,minp=18.0):
    b,j,_=st(); j0=float(j.get('gripper',0))
    if b.get('mode')!='REMOTE' or not b.get('armed') or b.get('fault'): raise RuntimeError('bridge not ready')
    leg=t50.move_leg(body,label,min_z=minz,expect_gripper=None,settle_after=True,min_path_z=minp)
    _,j1,_=st(); j1v=float(j1.get('gripper',0)); leg['jaw_before_deg']=round(j0,3); leg['jaw_after_deg']=round(j1v,3)
    if abs(j1v-j0)>1.0: raise RuntimeError(f'JAW MOVED {j0}->{j1v}')
    return leg
def rel(z,label,floor=20.0):
    _,_,p=st(); dz=round(float(z)-float(p['tip_mm'][2]),2)
    return move({'mode':'rel','dx_mm':0.0,'dy_mm':0.0,'dz_mm':dz,'tolerance_mm':1.5,'max_dz_frac':1.8,'min_tip_z_mm':float(floor)},label,minz=floor,minp=floor-2.0)
def main():
    if OUT.exists(): OUT.unlink()
    b,j,p=st(); print('[start]',b.get('mode'),b.get('armed'),b.get('fault'),'jaw',j.get('gripper'),'tip',p.get('tip_mm'),flush=True)
    proc=subprocess.run([str(ROOT/'.venv/bin/python'),str(ROOT/'tools/home_arm.py'),'--reason','task59 verify'],cwd=str(ROOT),capture_output=True,text=True,timeout=180)
    print((proc.stdout+proc.stderr).strip()[-300:],flush=True)
    if proc.returncode!=0: print('[abort] home'); return 1
    try:
        leg=move({'mode':'xyz','x_mm':-14.0,'y_mm':14.0,'z_mm':60.0,'tolerance_mm':4.0,'min_tip_z_mm':35.0},'d5 z60',minz=35.0,minp=30.0)
        time.sleep(0.6); measure('z60')
        for z,fl in ((45.0,40.0),(35.0,30.0),(28.0,24.0),(22.4,20.0)):
            leg=rel(z,f'd5 z{z:g}',fl); time.sleep(0.6); measure(f'z{z:g}'.replace('.','p'))
    except BaseException as exc:
        print('[EXCEPTION]',type(exc).__name__,exc,flush=True)
    finally:
        try:
            proc=subprocess.run([str(ROOT/'.venv/bin/python'),str(ROOT/'tools/home_arm.py'),'--reason','task59 verify end'],cwd=str(ROOT),capture_output=True,text=True,timeout=180)
            print('home:',(proc.stdout+proc.stderr).strip()[-300:],flush=True)
        except Exception as exc: print('home failed',exc)
        try:
            _,j2,_=st(); print('jaw end',j2.get('gripper'),'start',j.get('gripper'))
        except Exception as exc: print('state',exc)
    return 0
if __name__=='__main__': sys.exit(main())
