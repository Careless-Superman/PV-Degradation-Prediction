import argparse
import io
from pathlib import Path
import zipfile
import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw


def extract(im):

    im = im.convert('L')
    im.thumbnail((1200, 1200), Image.Resampling.LANCZOS)
    gray = np.asarray(im)
    smooth = cv2.GaussianBlur(gray, (5, 5), 0)
    _, binary = cv2.threshold(smooth, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    mask = binary > 0
    ys = np.flatnonzero(mask.mean(axis=1) > 0.15)
    xs = np.flatnonzero(mask.mean(axis=0) > 0.15)
    if not len(xs) or not len(ys):
        raise ValueError('No module region found')
    x0, x1, y0, y1 = int(xs[0]), int(xs[-1]+1), int(ys[0]), int(ys[-1]+1)
    if (x1-x0)*(y1-y0) < 0.15*gray.size:
        raise ValueError('Detected module is unusually small')

    dx, dy = max(1,round(.015*(x1-x0))), max(1,round(.015*(y1-y0)))
    x0,x1,y0,y1 = x0+dx,x1-dx,y0+dy,y1-dy
    crop = gray[y0:y1,x0:x1].astype(np.float32)
    med = float(np.median(crop))
    if med <= 5:
        raise ValueError('Module median intensity too low for stable normalization')
    a = crop/med
    q = np.percentile(a,[5,10,25,75,90,95])

    block = cv2.resize(a,(20,12),interpolation=cv2.INTER_AREA)
    local = cv2.GaussianBlur(a,(0,0),sigmaX=4)
    residual = a-local
    f = dict(raw_median=med,raw_saturation_fraction=float((crop>=254).mean()),
             crop_area_fraction=float(crop.size/gray.size),
             rel_std=float(a.std()),rel_p05=q[0],rel_p10=q[1],rel_p25=q[2],
             rel_p75=q[3],rel_p90=q[4],rel_p95=q[5],rel_iqr=q[3]-q[2],
             dark_fraction_50=float((a<.5).mean()),dark_fraction_70=float((a<.7).mean()),
             block_std=float(block.std()),block_p10=float(np.percentile(block,10)),
             dark_block_fraction_80=float((block<.8).mean()),
             local_residual_std=float(residual.std()),local_dark_fraction=float((residual<-.2).mean()))
    preview=Image.fromarray(gray).convert('RGB'); ImageDraw.Draw(preview).rectangle((x0,y0,x1-1,y1-1),outline='red',width=4)
    return f,preview


def main():
    p=argparse.ArgumentParser();p.add_argument('--images',required=True,type=Path);p.add_argument('--output',default=Path('el_features.csv'),type=Path);p.add_argument('--qc-dir',default=Path('el_qc'),type=Path);p.add_argument('--qc-limit',type=int,default=24);args=p.parse_args()
    archive=zipfile.ZipFile(args.images) if args.images.is_file() else None
    names=([n for n in archive.namelist() if n.lower().endswith(('.tif','.tiff'))] if archive else [str(n) for n in args.images.rglob('*') if n.suffix.lower() in ('.tif','.tiff')])
    if not names: raise SystemExit('No TIFF images found.')
    args.qc_dir.mkdir(parents=True,exist_ok=True)
    rows=[]
    try:
        for i,n in enumerate(sorted(names)):
            name=Path(n).name; row={'image_filename':name,'image_path':n,'status':'ok'}
            try:
                with (archive.open(n) if archive else open(n,'rb')) as stream:
                    with Image.open(stream) as im:
                        row['original_width'],row['original_height']=im.size
                        features,preview=extract(im)
                row.update(features)
                if i<args.qc_limit: preview.save(args.qc_dir/(f'{i:04d}_'+name+'.jpg'))
            except Exception as e:
                row.update(status='error',error=str(e))
            rows.append(row)
            if (i+1)%25==0 or i+1==len(names): print(f'{i+1}/{len(names)} processed',flush=True)
    finally:
        if archive: archive.close()
    data=pd.DataFrame(rows); data.to_csv(args.output,index=False)
    print(data.status.value_counts().to_string()); print(f'Saved {args.output}; QC images: {args.qc_dir}')

if __name__=='__main__': main()
