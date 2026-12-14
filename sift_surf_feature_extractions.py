import cv2, mahotas, numpy as np, pandas as pd
from scipy.spatial import cKDTree
import json, csv, time, math, platform
from pathlib import Path
from mahotas.features import surf

ROOT=Path(__file__).resolve().parent; OUT=ROOT/'results'; OUT.mkdir(exist_ok=True)
SCENES={'Cat':ROOT/'input_cat.jpg','Museum':ROOT/'input_museum.jpg'}
METHODS=['SIFT','SURF','AKAZE','ORB']; MAX_POINTS=6000; MATCH_CAP=1000
RATIO_MAIN=.75; RATIOS=[.65,.75,.85]; GEOM_TOL=4.0; REPEAT_TOL=3.0; TIME_REPEATS=7
COLORS={'SIFT':'#176B87','SURF':'#D27A36','AKAZE':'#539A62','ORB':'#8B6AAE'}


def resize_image(img,max_side=1100):
    h,w=img.shape[:2]; s=min(1.,max_side/max(h,w))
    return cv2.resize(img,(round(w*s),round(h*s)),interpolation=cv2.INTER_AREA) if s<1 else img

def warp(gray,H):
    h,w=gray.shape
    im=cv2.warpPerspective(gray,H,(w,h),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=127)
    mask=cv2.warpPerspective(np.full((h,w),255,np.uint8),H,(w,h),flags=cv2.INTER_NEAREST,borderMode=cv2.BORDER_CONSTANT,borderValue=0)
    return im,mask

def affine_H(w,h,angle=0.,scale=1.):
    a=cv2.getRotationMatrix2D((w/2.,h/2.),angle,scale)
    return np.vstack([a,[0.,0.,1.]])

def perspective_H(w,h,strength):
    src=np.float32([[0,0],[w-1,0],[w-1,h-1],[0,h-1]])
    s=float(strength)
    dst=np.float32([[s*w,s*h],[(1-s)*w,s*h],[(1-s/2)*w,(1-s/2)*h],[s/2*w,(1-s/2)*h]])
    return cv2.getPerspectiveTransform(src,dst)

def transform_xy(xy,H):
    if len(xy)==0: return xy.reshape(-1,2).astype(np.float32)
    p=np.c_[xy.astype(np.float64),np.ones(len(xy))]; q=(H@p.T).T
    return (q[:,:2]/q[:,2:3]).astype(np.float32)

def extract(gray,method):
    if method=='SURF':
        pts=surf.surf(gray.astype(np.float32)/255.,nr_octaves=4,nr_scales=6,initial_step_size=1,threshold=.0005,max_points=MAX_POINTS)
        if not pts.size: return [],np.empty((0,64),np.float32)
        order=np.argsort(-pts[:,3],kind='stable'); pts=pts[order]
        kps=[cv2.KeyPoint(float(p[1]),float(p[0]),float(max(2.,2*p[2])),float(math.degrees(p[5])),float(p[3])) for p in pts]
        return kps,pts[:,6:].astype(np.float32)
    if method=='SIFT': det=cv2.SIFT_create(nfeatures=0,contrastThreshold=.035,edgeThreshold=10)
    elif method=='AKAZE': det=cv2.AKAZE_create()
    elif method=='ORB': det=cv2.ORB_create(nfeatures=MAX_POINTS,fastThreshold=12)
    else: raise ValueError(method)
    kps,desc=det.detectAndCompute(gray,None)
    if desc is None or not kps:
        n=128 if method=='SIFT' else (32 if method=='ORB' else 61)
        return [],np.empty((0,n),np.uint8 if method in ('AKAZE','ORB') else np.float32)
    order=np.argsort([-kp.response for kp in kps],kind='stable')
    return [kps[i] for i in order],desc[order]

def xy(kps): return np.array([p.pt for p in kps],dtype=np.float32).reshape(-1,2)

def unique_indices(kps):
    # Keep the highest-response point at each rounded pixel (SIFT can emit several orientations at one location).
    seen=set(); ids=[]
    for i,k in enumerate(kps):
        key=(int(round(k.pt[0])),int(round(k.pt[1])))
        if key not in seen: seen.add(key); ids.append(i)
    return np.asarray(ids,dtype=int)

def unique_data(kps,desc):
    ix=unique_indices(kps); return [kps[i] for i in ix],desc[ix]

def in_valid(points,mask):
    h,w=mask.shape
    keep=(points[:,0]>=2)&(points[:,0]<w-2)&(points[:,1]>=2)&(points[:,1]<h-2)
    ix=np.flatnonzero(keep)
    if len(ix):
        xx=np.clip(np.rint(points[ix,0]).astype(int),0,w-1); yy=np.clip(np.rint(points[ix,1]).astype(int),0,h-1)
        ix=ix[mask[yy,xx]>0]
    return ix

def one_to_one_pairs(a,b,tol=REPEAT_TOL):
    if len(a)==0 or len(b)==0: return 0
    tree=cKDTree(b); near=tree.query_ball_point(a,tol)
    candidates=[]
    for i,js in enumerate(near):
        for j in js:
            d=float(np.linalg.norm(a[i]-b[j])); candidates.append((d,i,j))
    candidates.sort(); used_a=set(); used_b=set(); count=0
    for d,i,j in candidates:
        if i not in used_a and j not in used_b:
            used_a.add(i); used_b.add(j); count+=1
    return count

def repeatability(ref_kps,view_kps,H,mask,seed):
    rkp,_=unique_data(ref_kps,np.zeros((len(ref_kps),1),np.uint8)); vkp,_=unique_data(view_kps,np.zeros((len(view_kps),1),np.uint8))
    mapped=transform_xy(xy(rkp),H); rid=in_valid(mapped,mask); vid=in_valid(xy(vkp),mask)
    mapped=mapped[rid]; target=xy(vkp)[vid]; denom=min(len(mapped),len(target))
    if denom==0: return dict(repeated=0,repeatability_pct=0.,chance_pct=0.,above_chance_pct=0.,unique_reference=len(rid),unique_view=len(vid))
    observed=one_to_one_pairs(mapped,target)
    rng=np.random.default_rng(seed); chance=[]
    for _ in range(20):
        ang=rng.uniform(0,2*np.pi); dist=rng.uniform(40,80); delta=np.array([np.cos(ang),np.sin(ang)],np.float32)*dist
        shifted=mapped+delta; ok=in_valid(shifted,mask); sm=shifted[ok]; dd=min(len(sm),len(target))
        chance.append(100*one_to_one_pairs(sm,target)/dd if dd else 0.)
    observed_pct=100*observed/denom; chance_pct=float(np.mean(chance))
    return dict(repeated=observed,repeatability_pct=observed_pct,chance_pct=chance_pct,
                above_chance_pct=max(0.,observed_pct-chance_pct),unique_reference=len(rid),unique_view=len(vid))

def norm_for(method): return cv2.NORM_HAMMING if method in ('AKAZE','ORB') else cv2.NORM_L2

def evaluate(ref_kps,ref_desc,view_kps,view_desc,H,method,ratio):
    nquery=len(ref_desc)
    if nquery<2 or len(view_desc)<2:
        return dict(accepted=[],correct_mask=np.zeros(0,bool),accepted_count=0,rejected_count=nquery,correct_count=0,precision_pct=0.,ransac_inliers=0)
    matches=cv2.BFMatcher(norm_for(method)).knnMatch(ref_desc,view_desc,k=2)
    good=[m for pair in matches if len(pair)==2 for m,n in [pair] if m.distance<ratio*n.distance]
    if not good:
        return dict(accepted=[],correct_mask=np.zeros(0,bool),accepted_count=0,rejected_count=nquery,correct_count=0,precision_pct=0.,ransac_inliers=0)
    a=np.float32([ref_kps[m.queryIdx].pt for m in good]); b=np.float32([view_kps[m.trainIdx].pt for m in good])
    _,mask=cv2.findHomography(a,b,cv2.RANSAC,GEOM_TOL)
    err=np.linalg.norm(transform_xy(a,H)-b,axis=1); correct=err<=GEOM_TOL; nc=int(correct.sum())
    return dict(accepted=good,correct_mask=correct,accepted_count=len(good),rejected_count=nquery-len(good),
                correct_count=nc,precision_pct=100*nc/len(good),ransac_inliers=int(mask.sum()) if mask is not None else 0)

def select_equal(features,methods,cap=MATCH_CAP):
    pools={m:unique_data(*features[m]) for m in methods}
    n=min([cap]+[len(v[0]) for v in pools.values()])
    return n,{m:(pools[m][0][:n],pools[m][1][:n]) for m in methods}

def timed(gray,method):
    extract(gray,method); trials=[]; data=None
    for _ in range(TIME_REPEATS):
        t=time.perf_counter(); data=extract(gray,method); trials.append((time.perf_counter()-t)*1000)
    return data[0],data[1],float(np.median(trials))

def rotate_view(gray,angle):
    h,w=gray.shape; H=affine_H(w,h,angle,1.); im,mask=warp(gray,H); return im,H,mask

def scale_view(gray,scale):
    h,w=gray.shape; H=affine_H(w,h,0.,scale); im,mask=warp(gray,H); return im,H,mask

def noise_view(gray,sigma,seed):
    rng=np.random.default_rng(seed); im=np.clip(gray.astype(np.float32)+rng.normal(0.,sigma,gray.shape),0,255).astype(np.uint8)
    return im,np.eye(3),np.full(gray.shape,255,np.uint8)

def perspective_view(gray,strength):
    h,w=gray.shape; H=perspective_H(w,h,strength); im,mask=warp(gray,H); return im,H,mask

def baseline_views(gray,seed):
    h,w=gray.shape; scaleH=affine_H(w,h,22,.82); rot,mask=warp(gray,scaleH); H=scaleH
    persp,Hp,mp=perspective_view(gray,.08); noise,Hn,mn=noise_view(gray,12,seed)
    return [('Rotation + scale','rotation_scale','rotation_scale',rot,scaleH,mask),('Perspective warp','perspective','perspective',persp,Hp,mp),('Gaussian noise','noise','noise',noise,Hn,mn)]

def sweep_views(gray,seed):
    out=[]
    for a in [0,15,30,45,90]:
        im,H,m=rotate_view(gray,a); out.append(('rotation','angle_deg',float(a),im,H,m))
    for s in [.5,.7,1.,1.4,2.]:
        im,H,m=scale_view(gray,s); out.append(('scale','scale_factor',float(s),im,H,m))
    for sig in [5,12,25,40]:
        im,H,m=noise_view(gray,sig,seed+int(sig*10)); out.append(('noise','sigma',float(sig),im,H,m))
    for st in [.02,.05,.10,.15]:
        im,H,m=perspective_view(gray,st); out.append(('perspective','strength',float(st),im,H,m))
    return out

def draw_rich(img,kps,color,max_points=120):
    shown=[]
    for kp in kps:
        radius=max(24.,min(float(kp.size),85.)); shown.append(cv2.KeyPoint(kp.pt[0],kp.pt[1],radius,kp.angle,kp.response))
        if len(shown)>=max_points: break
    return cv2.drawKeypoints(img,shown,None,color=color,flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)

def resize_panel(img,max_h=420):
    h,w=img.shape[:2]; s=min(1.,max_h/h); return cv2.resize(img,(round(w*s),round(h*s)),interpolation=cv2.INTER_AREA),s

def draw_match_panel(img,view,k1,k2,res,label,goodcase):
    a,s=resize_panel(img); b=cv2.cvtColor(cv2.resize(view,(a.shape[1],a.shape[0]),interpolation=cv2.INTER_AREA),cv2.COLOR_GRAY2BGR)
    scale_k=lambda k:cv2.KeyPoint(k.pt[0]*s,k.pt[1]*s,max(1.,k.size*s),k.angle,k.response)
    aa=[scale_k(k) for k in k1]; bb=[scale_k(k) for k in k2]
    good=np.flatnonzero(res['correct_mask']); bad=np.flatnonzero(~res['correct_mask'])
    ids=list(good[:22]) if goodcase else list(good[:9])+list(bad[:15]); ms=[res['accepted'][int(i)] for i in ids]
    canvas=cv2.drawMatches(a,aa,b,bb,ms,None,matchColor=(120,120,120),flags=cv2.DRAW_MATCHES_FLAGS_NOT_DRAW_SINGLE_POINTS)
    off=a.shape[1]
    for i,m in zip(ids,ms):
        p1=tuple(np.rint(aa[m.queryIdx].pt).astype(int)); q=np.rint(bb[m.trainIdx].pt).astype(int); p2=(int(q[0]+off),int(q[1]))
        c=(45,205,60) if res['correct_mask'][i] else (40,45,235)
        cv2.line(canvas,p1,p2,c,1,cv2.LINE_AA); cv2.circle(canvas,p1,3,c,-1,cv2.LINE_AA); cv2.circle(canvas,p2,3,c,-1,cv2.LINE_AA)
    false=sum(not res['correct_mask'][i] for i in ids); text=f'{label} | {len(ids)-false} correct, {false} false'
    cv2.putText(canvas,text,(8,22),cv2.FONT_HERSHEY_SIMPLEX,.6,(255,255,255),3,cv2.LINE_AA); cv2.putText(canvas,text,(8,22),cv2.FONT_HERSHEY_SIMPLEX,.6,(20,20,20),1,cv2.LINE_AA)
    return canvas

def write_figures(cache,base_rows,rep_rows,sweep_rows,ratio_rows,examples):
    import matplotlib.pyplot as plt
    panels=[]
    for name in SCENES:
        im=cache[name]['color'].copy(); cv2.putText(im,name.upper(),(18,34),cv2.FONT_HERSHEY_SIMPLEX,.9,(255,255,255),4,cv2.LINE_AA); cv2.putText(im,name.upper(),(18,34),cv2.FONT_HERSHEY_SIMPLEX,.9,(15,15,15),2,cv2.LINE_AA); panels.append(resize_panel(im,520)[0])
    cv2.imwrite(str(OUT/'figure1_two_scenes.jpg'),cv2.hconcat(panels),[cv2.IMWRITE_JPEG_QUALITY,94])
    color=cache['Cat']['color']; kps=cache['Cat']['features']['original']
    rich=[]
    for m,c in [('SIFT',(210,165,40)),('SURF',(35,145,255))]:
        panel=draw_rich(color,kps[m][0],c); rich.append(panel)
    im=cv2.hconcat(rich); h,w=im.shape[:2]; im=cv2.copyMakeBorder(im,44,0,0,0,cv2.BORDER_CONSTANT,value=(248,248,248))
    for j,m in enumerate(['SIFT','SURF']):
        n=len(unique_data(*kps[m])[0]); cv2.putText(im,f'{m} | {len(kps[m][0]):,} raw points ({n:,} unique; 120 shown)',(j*w//2+12,30),cv2.FONT_HERSHEY_SIMPLEX,.55,(20,20,20),2,cv2.LINE_AA)
    cv2.imwrite(str(OUT/'figure2_rich_keypoints.jpg'),im,[cv2.IMWRITE_JPEG_QUALITY,94])
    cat=cache['Cat']; v=cat['views']['rotation_scale']
    k1=unique_data(*cat['features']['original']['SIFT'])[0]; k2=unique_data(*cat['features']['rotation_scale']['SIFT'])[0]
    a=draw_match_panel(cat['color'],v['gray'],k1,k2,examples[('SIFT','rotation_scale')],'SIFT',True)
    k1=unique_data(*cat['features']['original']['SURF'])[0]; k2=unique_data(*cat['features']['rotation_scale']['SURF'])[0]
    b=draw_match_panel(cat['color'],v['gray'],k1,k2,examples[('SURF','rotation_scale')],'Mahotas SURF',False)
    hh=min(a.shape[0],b.shape[0]); a=cv2.resize(a,(round(a.shape[1]*hh/a.shape[0]),hh)); b=cv2.resize(b,(round(b.shape[1]*hh/b.shape[0]),hh))
    cv2.imwrite(str(OUT/'figure3_correspondences.jpg'),cv2.hconcat([a,b]),[cv2.IMWRITE_JPEG_QUALITY,93])
    views=['rotation_scale','perspective','noise']; scenes=list(SCENES)
    fig,axs=plt.subplots(2,2,figsize=(11.5,7.6),constrained_layout=True)
    labels=[f'{s}\n{v}' for s in scenes for v in views]; x=np.arange(len(labels)); width=.18
    for j,m in enumerate(METHODS):
        rr=[r for r in base_rows if r['view_key']!='original' and r['method']==m]
        axs[0,0].bar(x+(j-1.5)*width,[r['precision_pct'] for r in rr],width,label=m,color=COLORS[m])
        axs[0,1].bar(x+(j-1.5)*width,[r['correct_matches'] for r in rr],width,label=m,color=COLORS[m])
        reps=[r for r in rep_rows if r['method']==m]
        axs[1,0].bar(x+(j-1.5)*width,[r['repeatability_pct'] for r in reps],width,label=m,color=COLORS[m])
    axs[0,0].set_title('Equal-pool descriptor precision'); axs[0,0].set_ylabel('Correct / accepted (%)'); axs[0,0].set_ylim(0,105)
    axs[0,1].set_title('Correct matches'); axs[0,1].set_ylabel('Count from equal pools')
    axs[1,0].set_title('Detector repeatability above chance'); axs[1,0].set_ylabel('Observed minus chance (%)')
    for ax in (axs[0,0],axs[0,1],axs[1,0]): ax.set_xticks(x,labels,fontsize=7); ax.grid(axis='y',alpha=.18); ax.legend(frameon=False,ncol=2,fontsize=8)
    times=[]; tl=[]
    for s in scenes:
        for m in METHODS:
            rr=next(r for r in base_rows if r['scene']==s and r['view_key']=='original' and r['method']==m)
            times.append(rr['median_ms']); tl.append(f'{s}\n{m}')
    axs[1,1].bar(np.arange(len(times)),times,color=[COLORS[m] for s in scenes for m in METHODS]); axs[1,1].set_title('Original-image extraction time'); axs[1,1].set_ylabel('Median milliseconds'); axs[1,1].set_xticks(np.arange(len(tl)),tl,fontsize=7); axs[1,1].grid(axis='y',alpha=.18)
    fig.suptitle('Baseline comparison across two scenes',fontweight='bold'); fig.savefig(OUT/'figure4_comparison_dashboard.png',dpi=190,bbox_inches='tight'); plt.close(fig)
    # Independent strength sweeps: precision and repeatability by each parameter, Cat scene.
    kinds=[('rotation','angle_deg','Rotation (degrees)'),('scale','scale_factor','Scale factor'),('noise','sigma','Noise standard deviation'),('perspective','strength','Perspective strength')]
    fig,axs=plt.subplots(4,2,figsize=(10.5,12),constrained_layout=True)
    frame=pd.DataFrame(sweep_rows)
    for ri,(kind,pcol,title) in enumerate(kinds):
        sub=frame[frame['kind']==kind]
        for m in METHODS:
            sm=sub[sub['method']==m].sort_values('value')
            axs[ri,0].plot(sm['value'],sm['precision_pct'],marker='o',label=m,color=COLORS[m])
            axs[ri,1].plot(sm['value'],sm['above_chance_pct'],marker='o',label=m,color=COLORS[m])
        axs[ri,0].set_title(title+' - precision'); axs[ri,0].set_ylabel('Correct / accepted (%)'); axs[ri,0].set_ylim(0,105); axs[ri,0].grid(alpha=.18)
        axs[ri,1].set_title(title+' - repeatability above chance'); axs[ri,1].set_ylabel('Observed minus chance (%)'); axs[ri,1].grid(alpha=.18)
        axs[ri,0].set_xlabel(pcol); axs[ri,1].set_xlabel(pcol); axs[ri,0].legend(frameon=False,ncol=2,fontsize=7); axs[ri,1].legend(frameon=False,ncol=2,fontsize=7)
    fig.suptitle('Independent parameter sweeps on the cat scene',fontweight='bold'); fig.savefig(OUT/'sweeps.png',dpi=180,bbox_inches='tight'); plt.close(fig)
    # Ratio threshold curves remain separate by baseline transform rather than pooled.
    fig,axs=plt.subplots(1,4,figsize=(13.8,3.7),constrained_layout=True)
    kinds0=[('rotation','Pure rotation'),('rotation_scale','Rotation + scale'),('perspective','Perspective'),('noise','Noise')]
    df=pd.DataFrame(ratio_rows)
    for ax,(kind,title) in zip(axs,kinds0):
        sub=df[df['view_key']==kind]
        for m in METHODS:
            sm=sub[sub['method']==m].groupby('ratio_threshold',as_index=False).apply(lambda g:pd.Series({'p':100*g.correct_matches.sum()/max(1,g.accepted_matches.sum())}),include_groups=False).reset_index(drop=True)
            ax.plot(sm['ratio_threshold'],sm['p'],marker='o',label=m,color=COLORS[m])
        ax.set_title(title); ax.set_xlabel('Lowe ratio'); ax.set_ylim(0,105); ax.grid(alpha=.18)
    axs[0].set_ylabel('Pooled precision (%)'); axs[-1].legend(frameon=False,fontsize=7)
    fig.suptitle('Ratio sweep grouped by transformation'); fig.savefig(OUT/'ratio_sweep.png',dpi=180,bbox_inches='tight'); plt.close(fig)

def main():
    cache={}; baseline=[]; rep_rows=[]; ratio_rows=[]; sweep_rows=[]; examples={}
    for si,(scene,path) in enumerate(SCENES.items()):
        color=cv2.imread(str(path),cv2.IMREAD_COLOR)
        if color is None: raise FileNotFoundError(path)
        color=resize_image(color); gray=cv2.cvtColor(color,cv2.COLOR_BGR2GRAY); h,w=gray.shape
        features={'original':{}}; times={}
        for method in METHODS:
            k,d,ms=timed(gray,method); features['original'][method]=(k,d); times[method]=ms
            baseline.append(dict(scene=scene,view='Original',view_key='original',kind='original',value='',method=method,
                                 raw_points=len(k),unique_points=len(unique_data(k,d)[0]),equal_pool='',accepted_matches='',rejected_matches='',correct_matches='',precision_pct='',ransac_inliers='',median_ms=round(ms,3)))
        view_records={}
        views=baseline_views(gray,20261119+si)
        for label,key,kind,im,H,mask in views:
            view_records[key]={'name':label,'kind':kind,'gray':im,'H':H,'mask':mask}
            features[key]={}
            for method in METHODS: features[key][method]=extract(im,method)
            common,pool_orig=select_equal(features['original'],METHODS)
            common2,pool_view=select_equal(features[key],METHODS); n=min(common,common2)
            # re-select exact same number across each method at this pair's operating point
            for method in METHODS:
                rk,rd=unique_data(*features['original'][method]); vk,vd=unique_data(*features[key][method]); rk,rd=rk[:n],rd[:n]; vk,vd=vk[:n],vd[:n]
                result=evaluate(rk,rd,vk,vd,H,method,RATIO_MAIN)
                rep=repeatability(*features['original'][method][:1],*features[key][method][:1],H,mask,2027+si) if False else None
                rep=repeatability(features['original'][method][0],features[key][method][0],H,mask,2027+si)
                rawr=len(features['original'][method][0]); rawv=len(features[key][method][0])
                rep_rows.append(dict(scene=scene,view=label,view_key=key,kind=kind,method=method,raw_reference=rawr,raw_view=rawv,
                    unique_reference=rep['unique_reference'],unique_view=rep['unique_view'],repeated_pairs=rep['repeated'],
                    repeatability_pct=round(rep['repeatability_pct'],2),chance_pct=round(rep['chance_pct'],2),above_chance_pct=round(rep['above_chance_pct'],2)))
                baseline.append(dict(scene=scene,view=label,view_key=key,kind=kind,value='',method=method,raw_points=rawv,
                    unique_points=len(unique_data(*features[key][method])[0]),equal_pool=n,accepted_matches=result['accepted_count'],
                    rejected_matches=result['rejected_count'],correct_matches=result['correct_count'],precision_pct=round(result['precision_pct'],2),
                    ransac_inliers=result['ransac_inliers'],median_ms=''))
                for threshold in RATIOS:
                    r=evaluate(rk,rd,vk,vd,H,method,threshold)
                    ratio_rows.append(dict(scene=scene,kind=kind,view_key=key,method=method,ratio_threshold=threshold,
                        equal_pool=n,accepted_matches=r['accepted_count'],rejected_matches=r['rejected_count'],correct_matches=r['correct_count'],precision_pct=round(r['precision_pct'],2)))
                if scene=='Cat' and key=='rotation_scale' and method in ('SIFT','SURF'): examples[(method,key)]=result
        cache[scene]={'color':color,'gray':gray,'features':features,'views':view_records,'times':times}
    # Pure-strength sweeps on the cat image. No rotation/scale mixtures are used here.
    cat=cache['Cat']; original=cat['gray']; base_features=cat['features']['original']
    for idx,(kind,param,value,im,H,mask) in enumerate(sweep_views(original,20261190)):
        fview={m:extract(im,m) for m in METHODS}
        n0,_=select_equal(base_features,METHODS); n1,_=select_equal(fview,METHODS); n=min(n0,n1)
        for j,method in enumerate(METHODS):
            rk,rd=unique_data(*base_features[method]); vk,vd=unique_data(*fview[method]); rk,rd=rk[:n],rd[:n]; vk,vd=vk[:n],vd[:n]
            r=evaluate(rk,rd,vk,vd,H,method,RATIO_MAIN)
            q=repeatability(base_features[method][0],fview[method][0],H,mask,seed=4000+idx*31+j)
            sweep_rows.append(dict(scene='Cat',kind=kind,parameter=param,value=value,method=method,
                raw_reference=len(base_features[method][0]),raw_view=len(fview[method][0]),equal_pool=n,
                accepted_matches=r['accepted_count'],rejected_matches=r['rejected_count'],correct_matches=r['correct_count'],
                precision_pct=round(r['precision_pct'],2),repeatability_pct=round(q['repeatability_pct'],2),
                chance_pct=round(q['chance_pct'],2),above_chance_pct=round(q['above_chance_pct'],2)))
            if kind=='rotation':
                for threshold in RATIOS:
                    rr=evaluate(rk,rd,vk,vd,H,method,threshold)
                    ratio_rows.append(dict(scene='Cat',kind='rotation',view_key='rotation',sweep_value=value,method=method,
                        ratio_threshold=threshold,equal_pool=n,accepted_matches=rr['accepted_count'],rejected_matches=rr['rejected_count'],
                        correct_matches=rr['correct_count'],precision_pct=round(rr['precision_pct'],2)))
    pd.DataFrame(baseline).to_csv(OUT/'comparison_results.csv',index=False)
    pd.DataFrame(rep_rows).to_csv(OUT/'repeatability_results.csv',index=False)
    pd.DataFrame(ratio_rows).to_csv(OUT/'ratio_sweep_results.csv',index=False)
    pd.DataFrame(sweep_rows).to_csv(OUT/'sweep_results.csv',index=False)
    write_figures(cache,baseline,rep_rows,sweep_rows,ratio_rows,examples)
    summary={'opencv_version':cv2.__version__,'mahotas_version':mahotas.__version__,'python_version':platform.python_version(),
       'methods':METHODS,'surf_implementation':'Mahotas SURF; OpenCV xfeatures2d SURF disabled in this binary.',
       'baseline_ratio':RATIO_MAIN,'ratio_values':RATIOS,'match_pool_cap':MATCH_CAP,'repeatability_tolerance_px':REPEAT_TOL,
       'repeatability_definition':'Keypoints are deduplicated to one per rounded pixel. Mutual one-to-one coordinate matches within 3 pixels, divided by the smaller visible unique set. Chance is the mean of 20 random 40-80 pixel shifts.',
       'border_policy':'Only mapped reference and detected target points inside the warped valid-image mask are counted.',
       'results':baseline,'repeatability':rep_rows,'ratio_sweep':ratio_rows,'parameter_sweeps':sweep_rows,
       'scenes':{s:{'image':str(SCENES[s].name),'size_pixels':[int(c['gray'].shape[1]),int(c['gray'].shape[0])]} for s,c in cache.items()}}
    (OUT/'experiment_summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    # Text summary to keep console output short and auditable.
    print('Methods:',', '.join(METHODS),'| baseline rows:',len(baseline),'| repeatability rows:',len(rep_rows),'| sweep rows:',len(sweep_rows))
    for kind in ['rotation','scale']:
        ss=pd.DataFrame(sweep_rows); ss=ss[ss.kind==kind]
        print(kind,ss.pivot(index='value',columns='method',values='precision_pct').to_dict())

if __name__=='__main__': main()

