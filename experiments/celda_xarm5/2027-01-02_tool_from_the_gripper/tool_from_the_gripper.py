"""Read only. Can the tool asked for be told apart WITHOUT the positions of the simulator, with what a real demonstration has: depth, pose of the arm, and where the gripper ended? The true places are only used to mark the exam."""
import sys, json, math, glob, numpy as np, cv2
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path; R=str(Path(__file__).resolve().parents[3])+"/"; sys.path[:0]=[R+"visuomotor_bringup",R+"tools/sim/celda_xarm5"]
import experts as E
from visuomotor_bringup.xarm5_interface import rpy_to_quat, quat_to_matrix
PL=json.load(open(R+"datasets/raw_sim/catalogs_v1_tool_places.json"))["demonstrations"]; PLAN=json.load(open(R+"experiments/celda_xarm5/catalogs_v1/plan.json"))["catalogs"]
S,C=math.sin(E.A),math.cos(E.A); FC=np.eye(4); FC[:3,:3],FC[:3,3]=np.array([[0,-C,-S],[1,0,0],[0,-S,C]]),E.CAM
A=np.radians(np.arange(0,360,5)); SIDE=np.stack([np.cos(A),np.sin(A)]); V,U=np.mgrid[:256,:256]; G=0.005; X0,Y0,W=0.30,-0.50,200
def inside(xy,o,m=0.008): return ((xy-np.array(o["at"]))@SIDE-np.array(o["rim"])).max(1)<=m
def one(job):
    tool,demo,dirty=job; rng=np.random.default_rng(demo); z=np.load(R+f"datasets/raw_sim/catalogs_v1_{tool}/episode_{demo:05d}.npz"); m=json.load(open(R+f"datasets/raw_sim/catalogs_v1_{tool}/episode_{demo:05d}.json"))
    K=np.array(m["camera"]["K"]).reshape(3,3); f=(K[0,0]*.4,K[1,1]*256/480); c=((K[0,2]+.5)*.4-.5,(K[1,2]+.5)*256/480-.5); t,rt,p=z["image_stamp"],z["robot_stamp"],z["robot_pose"]
    last=int(np.searchsorted(t,z["command_stamp"][np.argmax(z["command_gripper"]<-.005)]))-1; D=z["depth"]
    def pose(k): i=min(np.searchsorted(rt,t[k]),len(rt)-1); T=np.eye(4); T[:3,:3],T[:3,3]=quat_to_matrix(rpy_to_quat(*p[i][3:])),p[i][:3]/1000; return T
    frames=np.unique(np.linspace(0,last,14).astype(int)); P={}
    for k in frames:
        d=D[k]/1000.0
        if dirty:                                                        # as the real D435i: noise that grows with the distance, and holes
            d=np.where(d>0,d+rng.normal(0,0.0021*(d/0.8)**2),0)
            for _ in range(14): a,b=rng.integers(0,236,2); h,w=rng.integers(8,24,2); d[a:a+h,b:b+w]=0
        ok=(d>0.17)&(d<1.0)&(V<200); q=np.stack([(U-c[0])/f[0]*d,(V-c[1])/f[1]*d,d],-1)[ok]; T=pose(k)@FC; P[k]=q@T[:3,:3].T+T[:3,3]
    first=P[frames[0]]; h=np.histogram(first[:,2],np.arange(-0.05,0.25,0.002)); table=h[1][h[0].argmax()]+.001            # the table: the height most seen at the start
    hand=pose(last)@np.array([0,0,0.172,1.0])                                                            # where the gripper is about to close
    seen,hit=np.zeros((W,W)),np.zeros((W,W))
    for k,q in P.items():
        ij=((q[:,:2]-[X0,Y0])/G).astype(int); good=((ij>=0)&(ij<W)).all(1); q,ij=q[good],ij[good]; cell=ij[:,0]*W+ij[:,1]
        n=np.bincount(cell,minlength=W*W); u=np.bincount(cell[q[:,2]>table+.007],minlength=W*W); seen+=(n>0).reshape(W,W); hit+=((u>0)&(u>=.3*n)).reshape(W,W)
    solid=((hit>=2)&(hit>=.4*seen)).astype(np.uint8); joined=cv2.dilate(solid,np.ones((3,3),np.uint8)); _,lab=cv2.connectedComponents(joined)
    i,j=((hand[:2]-[X0,Y0])/G).astype(int); ii,jj=np.nonzero(lab); k=((ii-i)**2+(jj-j)**2).argmin(); mine=lab==lab[ii[k],jj[k]]
    pl=PL[f"{tool}/{demo}"]["tools"]; yes=tot=bad=marked=0
    for q in P.values():
        q=q[q[:,2]>table+.007]; ij=((q[:,:2]-[X0,Y0])/G).astype(int); good=((ij>=0)&(ij<W)).all(1); q,ij=q[good],ij[good]; mk=mine[ij[:,0],ij[:,1]]; tr=inside(q[:,:2],pl[tool]); ot=np.zeros(len(q),bool)
        for n,o in pl.items():
            if n!=tool: ot|=inside(q[:,:2],o)
        yes+=(mk&tr).sum(); tot+=tr.sum(); bad+=(mk&ot).sum(); marked+=mk.sum()
    return tool,dirty,100*yes/max(tot,1),100*bad/max(marked,1)
if __name__=="__main__":
    J=[(t,d["demo"],x) for t,Rr in PLAN.items() for d in [r for r in Rr if r["tools_on_table"]=="all"][::7] for x in (False,True)]
    with ProcessPoolExecutor(12) as ex: O=list(ex.map(one,J,chunksize=2))
    for x in (False,True):
        print("with the noise and the holes of the real camera" if x else "clean depth",f"({sum(o[1]==x for o in O)} demonstrations with the five tools)")
        for t in PLAN: 
            a=np.array([o[2:] for o in O if o[0]==t and o[1]==x]); print(f"   {t:15s} of its points, found: median {np.median(a[:,0]):5.1f} %, worst {a[:,0].min():5.1f} % | points of another tool by mistake: median {np.median(a[:,1]):4.1f} %, worst {a[:,1].max():5.1f} % | right (finds >90 %, mixes <5 %): {((a[:,0]>90)&(a[:,1]<5)).sum()} of {len(a)}")
