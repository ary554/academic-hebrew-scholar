import sys,numpy as np
from PIL import Image
from scipy import ndimage as ndi
src,dst=sys.argv[1:3]
im=Image.open(src).convert('RGB');a=np.asarray(im).astype(int)
h,s,v=[np.asarray(x).astype(int) for x in im.convert('HSV').split()]
blue=(h>130)&(h<190)&(s>70)          # PIL hue 0-255; blue ~ 150-175
white=(s<35)&(v>200)                 # mount border/label
paper=~(blue|white)
paper=ndi.binary_opening(paper,iterations=3)
lab,n=ndi.label(paper);sizes=ndi.sum(paper,lab,range(1,n+1))
k=int(np.argmax(sizes))+1;m=lab==k
m=ndi.binary_fill_holes(ndi.binary_closing(m,iterations=15))
ys,xs=np.where(m);y0,y1,x0,x1=ys.min(),ys.max(),xs.min(),xs.max()
out=a.copy();bg=np.median(a[m],axis=0);out[~m]=bg   # fill outside/holes with paper colour
Image.fromarray(out[y0:y1,x0:x1].astype('uint8')).save(dst)
print(src,'frag bbox',x0,y0,x1,y1,'area%',round(m.mean()*100,1))
