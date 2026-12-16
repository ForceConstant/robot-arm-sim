import importlib.util, json, sys, math
from pathlib import Path
import cv2, numpy as np
from scipy.optimize import least_squares
ROOT=Path('/home/brian/robot-arm-sim')
sys.path[:0]=[str(ROOT),str(ROOT/'live'),str(ROOT/'tools')]
spec=importlib.util.spec_from_file_location('t50',ROOT/'tools/task50_irl_20261208.py'); t50=importlib.util.module_from_spec(spec); spec.loader.exec_module(t50)
from chess_sim import fiducials
K=np.array([[float(t50.CAL['intrinsics'][0]),0,float(t50.CAL['intrinsics'][2])],[0,float(t50.CAL['intrinsics'][1]),float(t50.CAL['intrinsics'][3])],[0,0,1]],float)
DIST=np.asarray(t50.CAL['distortion'],float); CIT=np.asarray(t50.CAL['camera_in_tool'],float); GL=np.diag([1.,-1.,-1.])
pos=CIT[:3,3]; Rcv=GL@CIT[:3,:3].T; d0=Rcv@np.array([0.,0.,-1.]); o0=-Rcv@pos
e1=np.array([1.,0.,0.]); e1=e1-d0*(e1@d0); e1/=np.linalg.norm(e1); e2=np.cross(d0,e1)
def cluster(rect):
    c=cv2.cvtColor(rect,cv2.COLOR_BGR2RGB).astype(np.int16); R,G,B=c[:,:,0],c[:,:,1],c[:,:,2]
    m=((R-G)>45)&(G<150)&((B>G*0.9)|((R-G)>60))
    n,lab,st,ce=cv2.connectedComponentsWithStats(m.astype(np.uint8),8)
    bl=[(int(st[i][4]),float(ce[i][0]),float(ce[i][1]),i) for i in range(1,n) if st[i][4]>=4]
    par=list(range(len(bl)))
    def f(a):
        while par[a]!=a: par[a]=par[par[a]]; a=par[a]
        return a
    for i in range(len(bl)):
        for j in range(i+1,len(bl)):
            if (bl[i][1]-bl[j][1])**2+(bl[i][2]-bl[j][2])**2 < 55**2: par[f(i)]=f(j)
    g={}
    for i,b in enumerate(bl): g.setdefault(f(i),[]).append(b)
    best=None
    for gg in g.values():
        sel=np.isin(lab,[b[3] for b in gg]); ys,xs=np.where(sel)
        if best is None or sel.sum()>best[0]: best=(int(sel.sum()),float(xs.mean()),float(ys.mean()))
    return best
def hmgs(dets):
    obj=[];img=[]
    for d in dets: obj.append(np.asarray(t50.BOARD.layout.corners_mm(d.marker_id),float)); img.append(np.asarray(d.corners,float))
    return cv2.findHomography(np.vstack(obj).astype(float),np.vstack(img).astype(float),0)[0] if dets else None
def p2b(H,px):
    v=np.linalg.inv(H)@np.array([px[0],px[1],1.0]); return v[:2]/v[2]
obs=[]
for name,jf,fd in (('sweep','reports/task59_aim_sweep_20261215.json','reports/task59_aim_sweep_20261215_frames'),('repeat','reports/task59_aim_repeat_20261216.json','reports/task59_aim_repeat_20261216_frames')):
    D=json.loads((ROOT/jf).read_text())
    for e in D['entries']:
        tag=e['tag']; img=cv2.imread(str(ROOT/fd/f'{tag}.png'))
        dets=fiducials.detect_markers(cv2.cvtColor(img,cv2.COLOR_BGR2RGB))
        solved,_=t50.BOARD.solve(img) if len(dets)>=2 else (None,None)
        cl=cluster(img)
        if solved is None or cl is None: continue
        _,u,v=cl
        Rm=cv2.Rodrigues(np.asarray(solved['rvec'],float).reshape(3,1))[0]; tb=np.asarray(solved['tvec'],float).ravel()
        r=np.array([(u-K[0,2])/K[0,0],(v-K[1,2])/K[1,1],1.0]); r/=np.linalg.norm(r)
        s=float(Rm[:,2]@tb)/float(Rm[:,2]@r); P=s*r
        obs.append(dict(name=name,tag=tag,uv=(u,v),P=P,Rb=Rm,tb=tb,H=hmgs(dets),ids=sorted(int(d.marker_id) for d in dets),tip=e['pose']['tip_mm'],wf=e['joints']['wrist_flex'],rms=float(solved['rms_px'])))
def line(p):
    d=d0+p[2]*e1+p[3]*e2; d/=np.linalg.norm(d); O=o0+p[0]*e1+p[1]*e2; return O,d
def rv(p,obs_):
    O,d=line(p); return np.array([float(np.linalg.norm(np.cross(o['P']-O,d))) for o in obs_])
print('zero perp', np.round(rv(np.zeros(4),obs)*1000,2), 'rms',round(float(np.sqrt(np.mean(rv(np.zeros(4),obs)**2))*1000),2))
sol=least_squares(lambda p: rv(p,obs), np.zeros(4), method='lm', xtol=1e-14, ftol=1e-14, gtol=1e-14)
O,d=line(sol.x)
print('fit perp', np.round(rv(sol.x,obs)*1000,2),'rms',round(float(np.sqrt(np.mean(rv(sol.x,obs)**2))*1000),2))
print('offsets',np.round(sol.x[:2]*1000,1),'tilt',np.round(sol.x[2:],4),'angle',round(float(np.degrees(np.arccos(np.clip(d0@d,-1,1)))),2))
def boarderr(p,o):
    O,d=line(p); n=o['Rb'][:,2]; s=float(n@(o['tb']-O))/float(n@d); Q=O+s*d
    u=K[0,0]*Q[0]/Q[2]+K[0,2]; v=K[1,1]*Q[1]/Q[2]+K[1,2]
    lb=p2b(o['H'],o['uv']); ab=p2b(o['H'],(u,v)); return ab-lb
print('board-plane aim error after fit:')
for o in obs:
    e=boarderr(sol.x,o); print(f"  {o['name']:6s} {o['tag']:8s} |{np.linalg.norm(e):4.2f}| mm  ({e[0]:5.2f},{e[1]:5.2f})")
# leave-one-out
print('LOO board-plane aim error:')
for i,o in enumerate(obs):
    tr=[x for j,x in enumerate(obs) if j!=i]
    s_=least_squares(lambda p: rv(p,tr), np.zeros(4), method='lm')
    e=boarderr(s_.x,o); print(f"  LOO {o['name']:6s} {o['tag']:8s} |{np.linalg.norm(e):4.2f}| mm")

# tool-frame ray for the calibration file
Ot=Rcv.T@O+pos; dt=Rcv.T@d
print('CAL origin_tool_mm', np.round(Ot*1000,3).tolist())
print('CAL direction_tool', np.round(dt,5).tolist())
print('CAL perp_rms_mm', round(float(np.sqrt(np.mean(rv(sol.x,obs)**2))*1000),2))
print('CAL max_mm', round(float(np.max(np.linalg.norm([boarderr(sol.x,o) for o in obs],axis=1))),2))
