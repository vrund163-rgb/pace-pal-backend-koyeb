"""Pitch replay: ball path to the bounce, pitch lock and zones. Reads one frame at a time."""
import collections
import cv2
import numpy as np

cv2.setNumThreads(1)
W = np.load(__file__.replace("replay.py", "models/ball_model.npz"))


def predict(X):
    for i in range(2):
        X = np.maximum(X @ W[f"w{i}"] + W[f"b{i}"], 0)
    return 1 / (1 + np.exp(-np.clip((X @ W["w2"] + W["b2"])[:, 0], -50, 50)))


def feat(P,meta):
    p=P.reshape(len(P),16,16,4).astype(np.float32)/255
    rgb=p[...,:3]-p[...,:3].mean((1,2),keepdims=True)
    ex=np.c_[p[:,6:10,6:10,:3].mean((1,2)),meta[:,3]/300,meta[:,4]/40,meta[:,5]/40]
    return np.c_[rgb.reshape(len(p),-1)*3,p[...,3].reshape(len(p),-1)*3,ex].astype(np.float32)

def T(H,pts):
    return cv2.perspectiveTransform(np.float32(pts).reshape(-1,1,2),H).reshape(-1,2)
def I(H,pts):return T(H,pts).astype(np.int32)
orb=cv2.ORB_create(4000,fastThreshold=7);bf=cv2.BFMatcher(cv2.NORM_HAMMING,crossCheck=True)

def after(F,Hs,fb,step,x1,y1):
    C={}
    for s in range(1,15):
        i=fb+s*step
        if i+2*step>=len(F):break
        d=np.minimum(cv2.absdiff(F[i],F[i-2*step]).max(2),cv2.absdiff(F[i],F[i+2*step]).max(2))
        n,l,st,ce=cv2.connectedComponentsWithStats((d>14).astype(np.uint8))
        # small blobs that are bright, like the white ball
        C[s]=[ce[j] for j in range(1,n) if 2<=st[j,4]<=130 and st[j,2]<26 and st[j,3]<26 and F[i][int(ce[j][1]),int(ce[j][0])].min()>105 and np.hypot(*(ce[j]-[x1,y1]))<170]
    p0=np.array([x1,y1],float);best=(0,[])
    for s1 in (1,2,3):
        for a in C.get(s1,[]):
            u=(a-p0)/s1
            if not(2<np.hypot(*u)<24 and u[1]<-1.5):continue
            p=p0+u*s1;v=u.copy();last=s1;pts=[(fb+s1*step,int(a[0]),int(a[1]))];sc=1
            for s in range(s1+1,15):
                pr=p+v*(s-last);c=C.get(s,[])
                if c:
                    q=min(c,key=lambda q:np.hypot(*(q-pr)));e=np.hypot(*(q-pr))
                    if e<5:v=.6*v+.4*(q-p)/(s-last);p=q;last=s;pts.append((fb+s*step,int(q[0]),int(q[1])));sc+=1-e/8
                if s-last>2:break
            if sc>best[0]:best=(sc,pts)
    return best[1] if len(best[1])>=4 else []

def after_strict(F,fb,step,x1,y1):
    pts=[];p=np.float32([x1,y1]);v=None;miss=0
    for s in range(1,16):
        i=fb+s*step
        if i+2*step>=len(F):break
        d=np.minimum(cv2.absdiff(F[i],F[i-2*step]).max(2),cv2.absdiff(F[i],F[i+2*step]).max(2))
        n,l,st,ce=cv2.connectedComponentsWithStats((d>22).astype(np.uint8))
        best=None;bs=1e9
        for q in [ce[j] for j in range(1,n) if 3<=st[j,4]<=120 and st[j,2]<24 and st[j,3]<24]:
            u=(q-p)/(miss+1);sp=np.hypot(*u)
            if v is None:
                if 4<sp<22 and u[1]<-2 and abs(u[0])<-u[1] and sp<bs:best,bs=q,sp
            else:
                e=np.hypot(*(u-v))
                if e<4 and e<bs:best,bs=q,e
        if best is None:
            miss+=1
            if miss>1 or v is None:break
            continue
        v=(best-p)/(miss+1);p=best;miss=0;pts.append((i,int(p[0]),int(p[1])))
    return pts if len(pts)>=3 else []

def _link(A):
    C={}
    for f,x,y,p in A:C.setdefault(int(f),[]).append((x,y,p))
    tr=[]
    for i in sorted(C):
        for t in list(tr):
            (fa_,a),(fb,b)=t[-2:]
            g=i-fb
            if not 0<g<=4:continue
            v=(b-a)/(fb-fa_);pr=b+v*g
            c=[q for q in C[i] if np.hypot(*(np.array(q[:2])-pr))<8+.35*np.hypot(*v)*g]
            if c:
                q=min(c,key=lambda q:np.hypot(*(np.array(q[:2])-pr)));t.append((i,np.array(q[:2])))
        for j in range(i-3,i):
            for a in C.get(j,[]):
                for q in C[i]:
                    v=np.hypot(q[0]-a[0],q[1]-a[1])/(i-j)
                    if 4<v<75 and q[1]>a[1] and q[0]>a[0]:tr.append([(j,np.array(a[:2])),(i,np.array(q[:2]))])
    good=[]
    for t in tr:
        # cut at the lowest point in the picture: that is the bounce
        ys=[p[1] for _,p in t];t=t[:int(np.argmax(ys))+1]
        if len(t)<6:continue
        f=np.array([a for a,_ in t]);p=np.array([b for _,b in t])
        d=p[-1]-p[0]
        if d[0]<90 or d[1]<60:continue
        err=max(np.abs(p[:,k]-np.polyval(np.polyfit(f,p[:,k],3),f)).mean() for k in (0,1))
        if err<3:good.append((len(t)-err,t))
    out=[]
    for s,t in sorted(good,key=lambda g:-g[0]):
        if all(t[-1][0]<o[0][0]-20 or t[0][0]>o[-1][0]+20 for o in out):out.append(t)
    return out


def frames(path,n):
    c=cv2.VideoCapture(path);j=0
    while j<n:
        r,x=c.read()
        if not r:break
        yield j,cv2.resize(x,(720,1280),interpolation=cv2.INTER_AREA);j+=1
    c.release()
def replay(path,fb,x1,y1,step=2):
    end=fb+32*step
    for _,ref in frames(path,fb+1):pass
    orb=cv2.ORB_create(2000,fastThreshold=7);bf=cv2.BFMatcher(cv2.NORM_HAMMING,crossCheck=True)
    sc=0.667;S=np.diag([sc,sc,1.]);Si=np.linalg.inv(S)
    def gray(im):
        g=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY)
        return g if sc==1 else cv2.resize(g,None,fx=sc,fy=sc,interpolation=cv2.INTER_AREA)
    m=np.zeros((int(1280*sc),int(720*sc)),np.uint8);m[int(250*sc):int(1150*sc)]=255
    k0,d0=orb.detectAndCompute(gray(ref),m)
    ctr=np.float32([[200,600],[600,600],[650,1100],[100,1100]])
    ox,oy=max(x1-350,0),max(y1-350,0);crop={};q=[];last=np.eye(3);bad=0;A=[]
    buf=collections.deque(maxlen=5);i=0
    for j,x in frames(path,end):
        k1,d1=orb.detectAndCompute(gray(x),m);H=None
        if d1 is not None:
            mt=bf.match(d0,d1)
            if len(mt)>30:
                H,inl=cv2.findHomography(np.float32([k0[a.queryIdx].pt for a in mt]),np.float32([k1[a.trainIdx].pt for a in mt]),cv2.RANSAC,2.0*sc)
                if H is not None:H=Si@H@S
                if H is not None and inl.sum()<25:H=None
        if H is None:H=last;bad+=1
        last=H;q.append(T(H,ctr))
        if j>=fb-2*step:crop[j]=x[oy:oy+700,ox:ox+700].copy()
        if j<=fb+3*step and j%step==0:
            buf.append(x[300:1050].copy())
            if len(buf)==5:
                M=buf[2];d=np.minimum(cv2.absdiff(M,buf[0]).max(2),cv2.absdiff(M,buf[4]).max(2))
                K,l,s,ce=cv2.connectedComponentsWithStats((d>40).astype(np.uint8))
                mp=cv2.copyMakeBorder(np.dstack([M,d]),12,12,12,12,0);meta=[];P=[]
                for c in range(1,K):
                    X,Y,w,h,a=s[c]
                    if 3<=a<=600 and w<60 and h<60:
                        cx,cy=int(ce[c][0]),int(ce[c][1]);meta.append((i-2,cx,cy+300,a,w,h));P.append(cv2.resize(mp[cy:cy+24,cx:cx+24],(16,16),interpolation=cv2.INTER_AREA))
                if P and len(P)<3000:
                    meta=np.array(meta);pr=predict(feat(np.array(P),meta));g=pr>0.3
                    A+=list(np.c_[meta[g,:3],pr[g]])
            i+=1
    sm=[np.median(q[max(n-2,0):n+3],0) for n in range(len(q))]
    Hs=[cv2.getPerspectiveTransform(ctr,np.float32(s)) for s in sm]
    ns={'out':[]}
    if A:ns['out']=_link(np.array(A))
    best=max(ns['out'],key=len) if ns['out'] else []
    pre=[(int(f)*step,int(p[0]),int(p[1])) for f,p in best if int(f)*step<fb]
    class V:
        def __getitem__(s,n):return crop[n]
        def __len__(s):return len(q)
    post=after(V(),None,fb,step,x1-ox,y1-oy) or after_strict(V(),fb,step,x1-ox,y1-oy)
    post=[(f,a+ox,b+oy) for f,a,b in post]
    return pre,post,Hs,bad,len(A)



ZONES = [("YORKER", 0, 1.22, "#2882e6"), ("SLOT", 1.22, 2.5, "#b43cdc"), ("GOOD LENGTH", 2.5, 5.3, "#ffd700"),
         ("SHORT", 5.3, 10, "#f03c28"), ("BOUNCER", 10, 17, "#c8c8c8")]
RELEASE_M = 18.5   # assumed release distance from the far stumps
DROP_M = 2.1       # assumed release height


def candidates(path,step=2,limit=600):
    buf=collections.deque(maxlen=5);i=0;A=[]
    for j,x in frames(path,limit):
        if j%step:continue
        buf.append(x[300:1050].copy())
        if len(buf)==5:
            M=buf[2];d=np.minimum(cv2.absdiff(M,buf[0]).max(2),cv2.absdiff(M,buf[4]).max(2))
            K,l,s,ce=cv2.connectedComponentsWithStats((d>40).astype(np.uint8))
            mp=cv2.copyMakeBorder(np.dstack([M,d]),12,12,12,12,0);meta=[];P=[]
            for c in range(1,K):
                X,Y,w,h,a=s[c]
                if 3<=a<=600 and w<60 and h<60:
                    cx,cy=int(ce[c][0]),int(ce[c][1]);meta.append((i-2,cx,cy+300,a,w,h));P.append(cv2.resize(mp[cy:cy+24,cx:cx+24],(16,16),interpolation=cv2.INTER_AREA))
            if P and len(P)<3000:
                meta=np.array(meta);pr=predict(feat(np.array(P),meta));g=pr>0.3;A+=list(np.c_[meta[g,:3],pr[g]])
        i+=1
    return np.array(A)
def tracks(A):
    ns={'np':np,'A':A};exec(LINK,ns);return ns['out']

def find_bounce(path,step=2):
    A=candidates(path,step)
    out=_link(A) if len(A) else []
    if not out:return None
    tr=[(int(f)*step,float(p[0]),float(p[1])) for f,p in max(out,key=len)]
    end,xe,ye=tr[-1];f=np.array([t[0] for t in tr[-6:]])
    px=np.polyfit(f,[t[1] for t in tr[-6:]],2);py=np.polyfit(f,[t[2] for t in tr[-6:]],2)
    ox,oy=int(max(xe-350,0)),int(max(ye-350,0))
    crop={j:x[oy:oy+700,ox:ox+700].copy() for j,x in frames(path,end+40) if j>=end-2*step}
    class V:
        def __getitem__(s,n):return crop[n]
        def __len__(s):return max(crop)+1
    best=None
    for k in range(5):
        fb=end+k*step;x1,y1=np.polyval(px,fb),np.polyval(py,fb)
        post=after(V(),None,fb,step,x1-ox,y1-oy) or after_strict(V(),fb,step,x1-ox,y1-oy)
        post=[(a,b+ox,c+oy) for a,b,c in post][:5]
        if len(post)<3:continue
        g=np.array([p[0] for p in post]);qy=np.polyfit(g,[p[2] for p in post],1)
        if qy[0]>=0:continue              # not rising: no bounce seen
        ts=np.arange(end-step,post[0][0]+1)
        gap=np.abs(np.polyval(py,ts)-np.polyval(qy,ts));t=int(ts[gap.argmin()])
        if gap.min()<8 and (best is None or len(post)>best[0]):best=(len(post),t,int(np.polyval(px,t)),int(np.polyval(py,t)),post)
    return dict(track=(tr[0][0],end),confirmed=best is not None,bounce=best[1:4] if best else (end,int(xe),int(ye)),post=best[4] if best else [])


def run(path, fps, width, height, stumps, release_frame, bounce_frame, bounce):
    """All points in and out are in the original video's pixels."""
    k = width / 720
    xs, ys = stumps[0] / k, stumps[1] / k
    step = 2 if fps > 45 else 1
    auto = bounce_frame is None
    if auto:
        found = find_bounce(path, step)
        if not found or not found["confirmed"]:
            raise ValueError("Couldn't see the bounce. Tap the bounce frame and spot yourself.")
        bounce_frame, x1, y1 = found["bounce"]
    else:
        x1, y1 = int(bounce[0] / k), int(bounce[1] / k)
    if release_frame is not None and release_frame >= bounce_frame:
        raise ValueError("Release must come before the bounce.")
    # Camera shape from the stage 2 iPhone tripod setup: horizon 68 px above the far stumps.
    yh, xv = ys - 68, xs + 23

    def P(o, d):
        y = yh + 68 / (1 - d / 23)
        return (xv + (xs - xv) * (y - yh) / 68 + o * (y - yh) / 1.65, y)

    if y1 <= yh + 1:
        raise ValueError("The bounce is above the far stumps. Tap where the ball hits the pitch.")
    dist = 23 * (1 - 68 / (y1 - yh))
    line = (x1 - xv) * 1.65 / (y1 - yh) - (xs - xv) * 1.65 / 68
    if not -0.5 <= dist < 17:
        raise ValueError("That bounce is off the pitch. Check the bounce and far stumps taps.")

    pre, post, Hs, bad, _ = replay(path, bounce_frame, x1, y1, step)
    S = np.diag([k, k, 1.0])
    trail = pre + [(bounce_frame, x1, y1)] + post
    stuck = [(f, T(np.linalg.inv(Hs[f]), [(x, y)])[0]) for f, x, y in trail if f < len(Hs)]
    pace = None
    metres = float(np.hypot(RELEASE_M - dist, DROP_M))
    if release_frame is not None:
        pace = round(metres / ((bounce_frame - release_frame) / fps) * 3.6)
    zone = next((z for z in ZONES if dist < z[2]), ZONES[-1])
    return {
        "lengthM": round(float(dist), 1), "lineM": round(float(line), 2), "zone": zone[0],
        "paceKmh": pace, "bounceFrame": int(bounce_frame), "bounceAuto": auto,
        "bounce": [float(x1 * k), float(y1 * k)],
        "paceNote": "Estimate: average speed from release to bounce, release point assumed.",
        "trackedBeforeBounce": len(pre), "unalignedFrames": bad,
        "zones": [{"name": n, "colour": c, "points": [[float(v * k) for v in P(o, d)]
                   for o, d in ((-1.5, a), (1.5, a), (1.5, b), (-1.5, b))]} for n, a, b, c in ZONES],
        "trail": [{"frame": int(f), "x": float(q[0] * k), "y": float(q[1] * k)} for f, q in stuck],
        "homographies": [(S @ H @ np.linalg.inv(S)).ravel().tolist() for H in Hs],
    }
