import argparse, zipfile
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw


Image.MAX_IMAGE_PIXELS = 150_000_000


def bounds(a):

    sm=cv2.GaussianBlur(a,(7,7),0)
    level=max(4., .14*float(np.percentile(sm,90)))
    m=sm>level
    yy=np.flatnonzero(m.mean(axis=1)>.18); xx=np.flatnonzero(m.mean(axis=0)>.18)
    if not len(yy) or not len(xx): raise ValueError('No module found')
    x0,x1,y0,y1=int(xx[0]),int(xx[-1]+1),int(yy[0]),int(yy[-1]+1)
    if (x1-x0)*(y1-y0)<.15*a.size: raise ValueError('Module region too small')
    return x0,y0,x1,y1


def profile(a,axis):

    k=max(5,round(min(a.shape)/90)); k+=1-k%2
    kernel=(k,1) if axis==0 else (1,k)
    bg=cv2.blur(a,kernel)
    response=(bg-a)/np.maximum(bg,8.)

    p=np.percentile(response,70,axis=axis)
    return p


def grid_axis(p,n):
    L=len(p); step=L/n
    expected=np.arange(1,n)*step

    rad=max(3,round(.10*step)); found=[]; strengths=[]
    for t in expected:
        lo=max(1,round(t)-rad); hi=min(L-1,round(t)+rad+1)
        q=np.arange(lo,hi); v=p[q]-.04*((q-t)/rad)**2
        i=int(q[np.argmax(v)]); found.append(i); strengths.append(float(p[i]))
    strengths=np.array(strengths)

    score=float(.65*np.median(strengths)+.35*np.percentile(strengths,25)-.025*np.mean(np.abs(np.array(found)-expected)/rad))
    return np.array([0,*found,L]),score,float(np.mean(strengths>.035))


def extract(im):
    im=im.convert('L'); im.thumbnail((2400,2400),Image.Resampling.LANCZOS)
    gray=np.asarray(im); x0,y0,x1,y1=bounds(gray)
    a=gray[y0:y1,x0:x1].astype(np.float32); h,w=a.shape
    px,py=profile(a,0),profile(a,1)

    layouts=[(6,10),(6,12),(6,11),(6,20),(6,22),(6,24),(12,10),(12,11),(12,12),(8,12),(8,10),(5,10),(5,12)]
    layouts=sorted(set(layouts+[(c,r) for r,c in layouts]))
    cand=[]
    for r,c in layouts:
        ratio=(w/c)/(h/r)
        if not .40<=ratio<=2.5: continue
        xs,sx,cx=grid_axis(px,c); ys,sy,cy=grid_axis(py,r)

        penalty=.07*abs(np.log(ratio))+.015*max(0,r*c/60-1)
        score=(sx+sy)/2-penalty
        cand.append((score,r,c,xs,ys,sx,sy,cx,cy))
    if not cand: raise ValueError('No plausible grid layout')
    cand.sort(key=lambda z:z[0],reverse=True)
    score,r,c,xs,ys,sx,sy,cx,cy=cand[0]
    margin=score-cand[1][0] if len(cand)>1 else np.nan

    cells=[]; local=[]; low_local=[]; coarse=[]; sat=[]
    for i in range(r):
        for j in range(c):
            xa,xb=xs[j:j+2]; ya,yb=ys[i:i+2]
            dx=max(2,round(.08*(xb-xa))); dy=max(2,round(.08*(yb-ya)))
            z=a[ya+dy:yb-dy,xa+dx:xb-dx]
            if not z.size: raise ValueError('Empty cell interior')
            med=float(np.median(z)); cells.append(med)
            zz=z/max(med,5.)
            local.append(float(np.percentile(zz,90)-np.percentile(zz,10)))
            low_local.append(float((zz<.65).mean()))

            blocks=cv2.resize(zz,(8,8),interpolation=cv2.INTER_AREA)
            coarse.append(float((blocks<.75).mean()))
            sat.append(float((z>=254).mean()))
    m=np.array(cells); norm=max(float(np.median(m)),5.); rel=m/norm; mat=rel.reshape(r,c)
    nb=np.concatenate([np.abs(np.diff(mat,axis=0)).ravel(),np.abs(np.diff(mat,axis=1)).ravel()])
    f=dict(grid_rows=r,grid_cols=c,grid_count=r*c,grid_score=score,grid_margin=margin,
           grid_x_support=cx,grid_y_support=cy,grid_x_score=sx,grid_y_score=sy,
           grid_low_confidence=int(min(cx,cy)<.65 or (np.isfinite(margin) and margin<.025)),
           grid_crop_area=float(a.size/gray.size),cell_median_raw=norm,cell_saturation_mean=np.mean(sat),cell_saturation_max=np.max(sat),
           cell_rel_std=rel.std(),cell_rel_min=rel.min(),cell_rel_p05=np.percentile(rel,5),cell_rel_p10=np.percentile(rel,10),
           cell_rel_iqr=np.percentile(rel,75)-np.percentile(rel,25),cell_dark_frac_80=(rel<.8).mean(),cell_dark_frac_60=(rel<.6).mean(),
           cell_worst3_mean=np.sort(rel)[:3].mean(),cell_neighbor_mean=nb.mean(),cell_neighbor_p90=np.percentile(nb,90),
           cell_within_range_mean=np.mean(local),cell_within_range_p90=np.percentile(local,90),cell_within_dark_mean=np.mean(low_local),
           cell_within_dark_p90=np.percentile(low_local,90),cell_within_dark_max=np.max(low_local),
           cell_coarse_dark_mean=np.mean(coarse),cell_coarse_dark_max=np.max(coarse))
    preview=Image.fromarray(gray).convert('RGB'); d=ImageDraw.Draw(preview)
    for x in xs: d.line((x0+min(x,w-1),y0,x0+min(x,w-1),y1-1),fill=(50,220,100),width=2)
    for y in ys: d.line((x0,y0+min(y,h-1),x1-1,y0+min(y,h-1)),fill=(50,220,100),width=2)
    for i in range(r):
        for j in range(c):
            if mat[i,j]<.8:
                x=int(x0+(xs[j]+xs[j+1])/2); y=int(y0+(ys[i]+ys[i+1])/2)
                d.ellipse((x-8,y-8,x+8,y+8),fill='orange')
    d.text((10,10),f'{r} x {c} | confidence flag {f["grid_low_confidence"]} | orange = relative cell median < 0.8',fill='white',stroke_width=1,stroke_fill='black')
    preview.thumbnail((1200,1200),Image.Resampling.LANCZOS)
    return f,preview


def main():
    p=argparse.ArgumentParser();p.add_argument('--images',required=True,type=Path);p.add_argument('--output',default=Path('el_cell_features.csv'),type=Path);p.add_argument('--qc-dir',default=Path('el_cell_qc'),type=Path);p.add_argument('--qc-limit',type=int,default=60);p.add_argument('--limit',type=int,default=None);args=p.parse_args()
    archive=zipfile.ZipFile(args.images) if args.images.is_file() else None
    names=sorted([n for n in archive.namelist() if n.lower().endswith(('.tif','.tiff'))] if archive else [str(n) for n in args.images.rglob('*') if n.suffix.lower() in ('.tif','.tiff')]); names=names[:args.limit]
    if not names: raise SystemExit('No TIFF images found')
    args.qc_dir.mkdir(parents=True,exist_ok=True)

    qc=set(np.linspace(0,len(names)-1,min(args.qc_limit,len(names)),dtype=int)) if args.qc_limit else set(); flagged=0; rows=[]
    try:
        for i,n in enumerate(names):
            row=dict(image_filename=Path(n).name,image_path=n,status='ok')
            try:
                with (archive.open(n) if archive else open(n,'rb')) as stream:
                    with Image.open(stream) as im:
                        row['original_width'],row['original_height']=im.size
                        f,preview=extract(im)
                row.update(f)
                extra=f['grid_low_confidence'] and flagged<30
                if i in qc or extra:
                    preview.save(args.qc_dir/(f'{i:04d}_'+Path(n).name+'.jpg'),quality=85)
                    if extra: flagged+=1
            except Exception as e: row.update(status='error',error=str(e))
            rows.append(row)
            if (i+1)%25==0 or i+1==len(names):
                pd.DataFrame(rows).to_csv(args.output,index=False); print(f'{i+1}/{len(names)} processed',flush=True)
    finally:
        if archive: archive.close()
    data=pd.DataFrame(rows); data.to_csv(args.output,index=False);print(data.status.value_counts().to_string()); print(f'Saved {args.output}; QC images: {args.qc_dir}')

if __name__=='__main__': main()
