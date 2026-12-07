from pathlib import Path
import sys
import os
import threading
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
import traceback
import time
import gradio as gr
import pandas as pd
import numpy as np
from PIL import Image
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor
from extract_el_features import extract

ROOT=Path(__file__).resolve().parent
Image.MAX_IMAGE_PIXELS=200_000_000
MAX_PIXELS=30_000_000 if os.getenv("RENDER") or os.getenv("PORT") else 120_000_000
LOCK=threading.Lock()

def load_features(path):
    with Image.open(path) as im:
        if im.width*im.height > MAX_PIXELS:
            raise ValueError(f"Image exceeds this service’s {MAX_PIXELS:,}-pixel limit. Use the supplied example or run locally for larger images.")
        return extract(im)
COMPACT=['rel_std','rel_p10','rel_iqr','dark_fraction_50','block_std','dark_block_fraction_80','local_residual_std','local_dark_fraction']
COLS=[p+'_'+c for c in COMPACT for p in ['hi','lo','delta']]
data=pd.read_csv(ROOT/'validation_data.csv')
train=data[data.calibration_status.eq('Matched')]
model=Pipeline([('impute',SimpleImputer(strategy='median')),('scale',StandardScaler()),('rf',RandomForestRegressor(n_estimators=25,min_samples_leaf=3,random_state=73,n_jobs=1))])
model.fit(train[COLS],train.loss_pct)

def _predict(high,low):
    if not high or not low: raise gr.Error('Upload both original high-current and low-current EL images of the same module.')
    print("Reading high-current TIFF...", flush=True)
    h,hp=load_features(high)
    print("Reading low-current TIFF...", flush=True)
    l,lp=load_features(low)
    print("Running model prediction...", flush=True)
    row={p+'_'+c:v for c in COMPACT for p,v in [('hi',h[c]),('lo',l[c]),('delta',l[c]-h[c])]}
    y=float(model.predict(pd.DataFrame([row],columns=COLS))[0])
    warnings=[]
    for label,f in [('High',h),('Low',l)]:
        if f['raw_saturation_fraction']>.01: warnings.append(f'{label}-current image: more than 1% near-saturated pixels in processed crop.')
        if f['crop_area_fraction']<.5: warnings.append(f'{label}-current image: cropped area below 50%; inspect preview.')
    out_of_range=[c for c in COLS if row[c]<train[c].min() or row[c]>train[c].max()]
    if out_of_range: warnings.append(f'{len(out_of_range)} of 24 features lie outside training ranges; extrapolation may be unreliable.')
    message=f'### Estimated apparent power loss: {y:.3f}%\nPrimary grouped CV: MAE 0.604 percentage points; R² 0.502. This is not an individual prediction interval. Negative estimates indicate apparent power gain relative to reference.\n\n'+ ('**Quality flags:** '+ ' '.join(warnings) if warnings else 'No automated screening flags; visually check both crop previews.')
    features=pd.DataFrame({'Feature':COMPACT,'High current':[h[c] for c in COMPACT],'Low current':[l[c] for c in COMPACT],'Low − high':[l[c]-h[c] for c in COMPACT]})
    return message,hp,lp,features

def predict(high, low):
    start = time.monotonic()
    try:
        print("Prediction request received", flush=True)
        with LOCK:
            out = _predict(high, low)
        print(f"Prediction completed in {time.monotonic()-start:.2f} s", flush=True)
        return out
    except Exception as exc:
        traceback.print_exc()
        raise gr.Error(f"Prediction failed: {type(exc).__name__}: {exc}") from exc

pred=pd.read_csv(ROOT/'validation_predictions.csv')
held=pred[(pred.subset=='Matched') & (pred.scheme=='Unseen physical modules')].reset_index(drop=True)
choices=[(f"Module {r.Mod_ID} | {Path(r.IVPath).name}",str(i)) for i,r in held.iterrows()]
def example_prediction():
    return predict(str(next((ROOT/"examples").glob("*80.tiff"))), str(next((ROOT/"examples").glob("*20.tiff"))))

def heldout(choice):
    r=held.iloc[int(choice)]
    return pd.DataFrame({'Quantity':['Measured apparent loss (%)','EL-only prediction (%)','Metadata prediction (%)','Hybrid prediction (%)','Absolute EL error (pp)'],'Value':[r.loss_pct,r['Module EL RF'],r['Metadata RF'],r['Hybrid EL Ridge100'],abs(r.loss_pct-r['Module EL RF'])]}).round(4),f'Validation fold {r.fold}. This prediction was generated without training on this physical module. Module design may be represented in training.'

with gr.Blocks(title='PV EL Degradation Estimator') as app:
    gr.Markdown('# Photovoltaic Module Power-Loss Estimator\nResearch prototype · paired electroluminescence imaging · Random Forest regression\n\n**Scope:** Previously represented module designs, compatible image acquisition. Estimates apparent change relative to reference I–V power, not confirmed irreversible degradation. Not a certified inspection tool. Unseen designs performed poorly in validation.')
    with gr.Tab('Predict from images'):
        gr.Markdown('Upload the original high-current (approximately 80% Isc) and low-current (approximately 20% Isc) EL images for the same module. Do not substitute ordinary photographs. Cropping and features reproduce the project pipeline.')
        with gr.Row():
            hi=gr.File(label='High-current EL image',file_types=['.tif','.tiff','.png','.jpg','.jpeg'],type='filepath'); lo=gr.File(label='Low-current EL image',file_types=['.tif','.tiff','.png','.jpg','.jpeg'],type='filepath')
        run=gr.Button('Estimate power loss',variant='primary'); sample=gr.Button('Run supplied sample TIFFs'); result=gr.Markdown()
        gr.Markdown(f'Hosted image limit: {MAX_PIXELS:,} pixels per image. The supplied sample is from the fitted training set and demonstrates functionality, not independent accuracy. Use the validation tab for held-out predictions.')
        with gr.Row():
            hp=gr.Image(label='High-current crop preview',interactive=False); lp=gr.Image(label='Low-current crop preview',interactive=False)
        ft=gr.Dataframe(interactive=False,label='Extracted optical features')
        run.click(predict,[hi,lo],[result,hp,lp,ft],queue=False)
        sample.click(example_prediction,outputs=[result,hp,lp,ft],queue=False)
    with gr.Tab('Held-out validation examples'):
        gr.Markdown('These are stored out-of-fold predictions, not predictions from a model trained on the selected example.')
        choice=gr.Dropdown(choices=choices,value=choices[0][1],label='Select measurement record')
        values=gr.Dataframe(interactive=False); info=gr.Markdown()
        choice.change(heldout,choice,[values,info],queue=False); app.load(heldout,choice,[values,info],queue=False)
    with gr.Tab('Model evaluation'):
        gr.Markdown('233 calibration-matched records, 174 physical modules, 18 module designs. Five-fold grouped validation. EL-only model does not outperform the metadata benchmark.')
        gr.Image(value=str(ROOT/'figures'/'validation_mae.png'),interactive=False,label='Validation comparison')
        gr.Image(value=str(ROOT/'figures'/'el_feature_importance.png'),interactive=False,label='EL feature importance')

if __name__ == '__main__':
    print(f"Python {sys.version.split()[0]} | Gradio {gr.__version__}", flush=True)
    if '--self-test' in sys.argv:
        high = next((ROOT/'examples').glob('*80.tiff'))
        low = next((ROOT/'examples').glob('*20.tiff'))
        message, high_preview, low_preview, features = predict(str(high), str(low))

        for component, value in zip([result, hp, lp, ft], [message, high_preview, low_preview, features]):
            component.postprocess(value)
        print(message, flush=True)
        print(f"Previews: {high_preview.size}, {low_preview.size}; features: {features.shape}", flush=True)
    else:
        app.launch(share=False, server_name='0.0.0.0' if os.getenv('PORT') else '127.0.0.1',
                   server_port=int(os.getenv('PORT','7861')), show_error=True, inline=False,
                   inbrowser=False, max_file_size='30mb')
