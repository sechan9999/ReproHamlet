import zipfile, io, os, sys, numpy as np
from PIL import Image
OUT=os.environ.get("DATA_DIR", "data")
def run(zp, sub, pref):
    os.makedirs(f"{OUT}/{sub}", exist_ok=True); n=0
    with zipfile.ZipFile(zp) as z:
        for info in z.infolist():
            nm=info.filename
            if not (nm.lower().endswith('.png') and '/CXR_png/' in nm and pref in os.path.basename(nm)): continue
            if '..' in nm or nm.startswith('/'): continue
            im=Image.open(io.BytesIO(z.read(info))).convert('L')
            # HaMLET-style: trim solid borders
            a=np.asarray(im); keep_r=np.where(a.std(1)>2)[0]; keep_c=np.where(a.std(0)>2)[0]
            if len(keep_r) and len(keep_c): a=a[keep_r[0]:keep_r[-1]+1, keep_c[0]:keep_c[-1]+1]
            im=Image.fromarray(a); im.thumbnail((512,512)); im.save(f"{OUT}/{sub}/{os.path.basename(nm)}"); n+=1
    print(sub,n,flush=True)
run(os.environ.get("ZIP_DIR", "zips") + "/MontgomerySet.zip","montgomery","MCUCXR")
run(os.environ.get("ZIP_DIR", "zips") + "/ChinaSet_AllFiles.zip","shenzhen","CHNCXR")
