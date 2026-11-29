import numpy as np, cv2
from PIL import Image,ImageDraw,ImageFont
from pathlib import Path
p=Path(__file__).resolve().parent; W,H=960,360
# Original procedural iridescent metallic surface, inspired by reference, not a photo edit.
x,y=np.meshgrid(np.linspace(-1.6,1.6,420),np.linspace(-1.08,1.08,340)); r=np.hypot(x,y); a=np.arctan2(y,x)
font='/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'; bold='/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf'
for dark in (False,True):
 frames=[]; bg=12 if dark else 250; fg=240 if dark else 20
 for k in range(64):
  t=2*np.pi*k/64
  R=0.89+0.15*np.cos(3*a+t)+0.09*np.sin(2*a-t)+0.06*np.cos(4*a+2*t)
  q=r/R; z=np.sqrt(np.clip(1-q*q,0,1)); height=z*(0.77+0.17*np.sin(3*x+2*y+t)+0.12*np.cos(4*y-2*x-t))
  dy,dx=np.gradient(height,y[:,0],x[0]); nx=-dx; ny=-dy; nz=np.ones_like(nx); norm=np.sqrt(nx*nx+ny*ny+1); nx/=norm; ny/=norm; nz/=norm
  rx=2*nx*nz; ry=2*ny*nz; rz=2*nz*nz-1
  s=ry+0.28*rx+0.15*np.sin(3*rx+t*.0)
  lum=0.16+0.70*np.exp(-((s-.47)/.36)**2)+0.55*np.exp(-((s+.72)/.20)**2)+0.37*np.exp(-((s+.04)/.07)**2)+0.12*rz
  lum=np.clip(lum,0,1); rgb=np.stack([lum*.99,lum,lum*1.025],-1)
  hue=(0.54+0.23*np.sin(a*2+t*.3)+0.19*np.cos(a*3-t))%1
  hsv=np.stack([hue*179,np.full_like(hue,220),np.full_like(hue,250)],-1).astype('uint8'); spectral=cv2.cvtColor(hsv,cv2.COLOR_HSV2RGB)/255
  rim=np.exp(-((q-.965)/.035)**2)*.63+np.exp(-((q-.87)/.055)**2)*.12
  rgb=rgb*(1-rim[...,None])+spectral*rim[...,None]
  alpha=np.clip((1-q)*130,0,1)[...,None]; rgb=rgb*alpha+bg/255*(1-alpha)
  obj=Image.fromarray(np.uint8(np.clip(rgb*255,0,255))).resize((420,340),Image.Resampling.LANCZOS)
  im=Image.new('RGB',(W,H),(bg,)*3); im.paste(obj,(535,10)); d=ImageDraw.Draw(im)
  muted=(155,)*3 if dark else (95,)*3
  d.text((42,38),'INDEPENDENT TECHNICAL INVESTIGATIONS',font=ImageFont.truetype(font,13),fill=muted)
  d.text((38,107),'NAGARSON.',font=ImageFont.truetype(bold,61),fill=(fg,)*3)
  d.text((42,193),'Numerical correctness in',font=ImageFont.truetype(font,23),fill=(fg,)*3)
  d.text((42,224),'ML and GPU software.',font=ImageFont.truetype(font,23),fill=(fg,)*3)
  d.line((42,292,470,292),fill=muted,width=1);d.text((42,307),'INVESTIGATE  /  REPRODUCE  /  VERIFY',font=ImageFont.truetype(font,12),fill=muted)
  frames.append(im.quantize(colors=256,method=Image.Quantize.MEDIANCUT))
 mode='dark' if dark else 'light'; frames[0].save(p/f'hero-{mode}.gif',save_all=True,append_images=frames[1:],duration=100,loop=0,optimize=True); frames[0].convert('RGB').save(p/f'hero-{mode}-static.png')
